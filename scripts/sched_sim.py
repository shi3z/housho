#!/usr/bin/env python3
"""Discrete-event simulation of the HOUSHO state-seat scheduler (EVERY NUMBER IT PRINTS IS SIMULATED).

Models src/scheduler/scheduler.cpp (Scheduler::rotate / step / finish) driven by the workload of
tests/vcm3_engine_check.cpp, with a step-time model calibrated on results/native_cuda/vcm3_engine_run2/*.txt.
Nothing here touches the engine, the GPU or the scheduler source.

  scripts/sched_sim.py validate            baseline against the measured 64/128/256 runs (+ the 300 ms tool-wait run)
  scripts/sched_sim.py compare             all policies x agents x workloads x seeds -> results/native_cuda/sched_sim/
  scripts/sched_sim.py one --agents 256 --policy age_nokick [--tool-wait-ms 300] [--heavy] [--seed 3]

What is modelled as in the C++ (baseline):
  * one step = one token for every seated decoding context + prompt rows for the seated prefilling ones:
    budget min(n_batch - decoders, 256 if anybody decodes else n_batch=2048), equal shares then the remainder in
    (last_served, id) order; the step that evaluates the last prompt token yields the first generated token
  * a new turn evaluates its prompt + 1 token (the last generated one), as measured (re_evaluated = 1 per turn)
  * rotate(): seated sorted by run_since, queue = parked by park_since then fresh by submit time; the queue is seated
    in order while seats are free; otherwise the head may push out the longest-running seated context that had its
    quantum (64 generated tokens; never reached by 48..52-token turns) or, if the head waited >= 60 s, the
    longest-running one regardless; the pushed-out context is parked with a NEW park_since (back of the queue), its
    state is sent out, the head becomes "incoming", is prefetched on the next rotate and seated on the one after;
    while an incoming context is pending nobody else is seated (rotate returns early)
  * finish() frees the seat; the agent's next turn queues again as a fresh job
  * recurrent states: 32 buffers, lazily evicted least-recently-used when a step needs a buffer (QwenGpu::acquire_buf)
Simplified / not modelled (see README): sequence-id fragmentation and defragment() relocations (and the state
transfers they cause), KV page memory (assumed to fit), thread timing of submissions, seats_blocking (2 s timeout).
"""
import argparse, csv, json, math, os, random, statistics, sys

SEATS = 32
N_BATCH = 2048
PREFILL_CHUNK = 256
INF = float("inf")

# ---- step-time model, calibrated on vcm3_engine_run2 (GPU at 83 C, its steady state under this load) -------------
# forward ms = THERMAL * (A + B * decoding rows + C * prompt rows) + residual
#   ref_a256 (26.90 dec, 51.3 prompt rows -> 151.65 ms), kv_ref (11.54, 167.1 -> 280.14 ms) and the first-token wait of
#   a wave of 32 prompts (4 steps of 2048 prompt rows + 1 -> 11.09 s hot, 8.99 s cool) leave one degree of freedom;
#   three settings that all satisfy the two step-time means bracket it.
CAL = {"mid": (59.0, 1.06, 1.25), "lowc": (71.7, 0.68, 1.20), "highc": (46.5, 1.43, 1.30)}
# time outside the forward pass per step: (wall - busy) / steps = 1.3 ms without logit capture (async_* runs) and
# 9.9 ms with capture 8 at 27.4 rows with logits (ref runs) -> 0.313 ms per captured row
POST_BASE_MS, POST_ROW_MS = 1.3, 0.313
# GPU temperature: the same row mix took 131.94 / 142.42 / 151.65 ms in ref_a64 (57->69 C) / ref_a128 (77->83 C) /
# ref_a256 (83 C). seats_a64 started at 69 C: interpolated. Everything else ran at 83 C.
THERMAL = {"ref64": 0.870, "ref128": 0.939, "ref256": 1.0, "seats64": 0.911, "hot": 1.0}
# Seat-mode residual: measured forward ms of the seats runs minus the model at their own row mix:
#   64: < 0 (clamped to 0), 128: +0.9 ms/step, 256: +13.7 ms/step. NOT explained by the saved logs (candidates:
#   more forward passes from fragmented sequence ids, transfers stalling the compute stream, deeper throttling).
#   'step': charged per step, state transfers cost nothing (optimistic for policies that move more states).
#   'xfer': the same total charged per simulated state transfer (calibrated on the baseline; 256 agents: ~12 ms),
#           at least XFER_FLOOR_MS (pessimistic at 64 / 128 agents, where the measured residual is ~0).
RESID_STEP_MS = {64: 0.0, 128: 0.9, 256: 13.7}
XFER_FLOOR_MS = 3.2
SWAP_MS = 6.4            # measured state swap p50 (out + in), used by the dynamic quantum rule only

MEASURED = {  # results/native_cuda/vcm3_engine_run2
    "seats64":  dict(tok_s=191.85, wall_s=66.72, steps=457, dec=27.45, pre=52.3, step_ms=135.77, parks=224, rotations=0, evictions=223, reloads=205, park_total=1923.5, park_max=15.88, ttft_max=22.88),
    "seats128": dict(tok_s=172.67, wall_s=148.27, steps=878, dec=28.58, pre=54.4, step_ms=158.16, parks=480, rotations=0, evictions=530, reloads=458, park_total=12749.8, park_max=50.02, ttft_max=54.21),
    "seats256": dict(tok_s=158.78, wall_s=322.45, steps=1773, dec=28.30, pre=54.0, step_ms=170.21, parks=1102, rotations=110, evictions=1344, reloads=1126, park_total=62995.9, park_max=123.74, ttft_max=124.55),
    "tool64":   dict(tok_s=196.8, wall_s=97.5, steps=655, dec=28.72, pre=45.3, step_ms=147.5, parks=352, rotations=0, evictions=380, reloads=331, park_total=2738, park_max=16.1, ttft_max=22.9),  # mean of async_lazy, async_lazy2 (192.64 / 199.02 tok/s)
    "ref64":    dict(tok_s=193.71, wall_s=66.08, steps=466, dec=26.92, pre=51.3, step_ms=131.94, ttft_max=8.99),
    "ref128":   dict(tok_s=180.53, wall_s=141.81, steps=931, dec=26.95, pre=51.3, step_ms=142.42, ttft_max=10.66),
    "ref256":   dict(tok_s=169.90, wall_s=301.35, steps=1865, dec=26.90, pre=51.3, step_ms=151.65, ttft_max=11.09),
}

# ---- policies ----------------------------------------------------------------------------------------------------
# order      'park'   baseline: parked by park_since, then fresh by submit time
#            'score'  score = seconds since the JOB was submitted (a pushed-out context keeps its age)
#                             + w_tool if the job continues a context (returns from a tool) + w_res if its state is resident
# quantum    generated tokens after which a seated context may be pushed out by the queue head; 'dyn' = swap-aware
# max_wait   the queue head pushes somebody out regardless of the quantum when it has waited this long (s)
# victim     'longest' baseline (longest-running first) | 'remaining' (most work left first)
# protect    a context with at most this many tokens left to generate (and no prompt left) is never pushed out
# min_run    a context pushed out on the max_wait rule must have generated at least this many tokens since it was seated
# protocol   'baseline' one incoming context at a time, seated 2 steps later, nobody else seated meanwhile
#            'direct'   pushed-out and incoming contexts change places in the same rotate(), any number per step
BASE = dict(order="park", w_tool=0.0, w_res=0.0, quantum=64, max_wait=60.0, victim="longest", protect=0, min_run=0, protocol="baseline", dyn_f=0.05)
POLICIES = {
    "baseline":        {},
    "nokick":          dict(max_wait=INF),                                         # diagnostic: no forced rotation at all
    "age":             dict(order="score"),                                        # (1)
    "tool":            dict(order="score", w_tool=20.0),                           # (1)+(2)
    "tool_only":       dict(order="score", w_tool=1e6),                            # (2) without ageing: strict priority
    "dynq":            dict(quantum="dyn", protocol="direct"),                     # (3)
    "q16":             dict(quantum=16, protocol="direct"),                        # fixed short quantum, for contrast
    "q16_base":        dict(quantum=16),                                           # what --quantum 16 of the test does today
    "q24_base":        dict(quantum=24),
    "res":             dict(order="score", w_res=30.0),                            # (1)+(4)
    "res_only":        dict(order="score", w_res=1e6),                             # (4) without ageing
    "hard45":          dict(order="score", max_wait=45.0, victim="remaining", protect=8, min_run=16, protocol="direct"),   # (5)
    "hard60":          dict(order="score", max_wait=60.0, victim="remaining", protect=8, min_run=16, protocol="direct"),
    "hard90":          dict(order="score", max_wait=90.0, victim="remaining", protect=8, min_run=16, protocol="direct"),
    "age_nokick":      dict(order="score", max_wait=INF),                          # (1), forced rotation off
    "age_protect":     dict(order="score", victim="remaining", protect=8),         # (1)+(5) with the baseline 60 s
    "age_tool_nokick": dict(order="score", w_tool=20.0, max_wait=INF),
    "age_tool60_nokick": dict(order="score", w_tool=60.0, max_wait=INF),
    "age_res_nokick":  dict(order="score", w_res=30.0, max_wait=INF),
    "age_dynq":        dict(order="score", quantum="dyn", protocol="direct", max_wait=INF),
    "age_tool_res_hard90": dict(order="score", w_tool=10.0, w_res=10.0, max_wait=90.0, victim="remaining", protect=8, min_run=16, protocol="direct"),
    "age_hard2x":      dict(order="score", max_wait="2x", victim="remaining", protect=8, min_run=16, protocol="direct"),   # adaptive bound
}


class Agent:
    __slots__ = ("id", "turn", "len", "job", "pending", "target", "tokens", "decoding", "t_submit", "seated", "parked", "park_since",
                 "incoming", "run_since", "run_tokens", "last_served", "resident", "host", "last_used", "arrive", "done")

    def __init__(self, i):
        self.id, self.turn, self.len, self.job = i, 0, 0, False
        self.pending = self.target = self.tokens = 0
        self.decoding = self.seated = self.parked = False
        self.incoming = 0
        self.t_submit = self.park_since = self.run_since = 0.0
        self.run_tokens = 0
        self.last_served = 0
        self.resident = self.host = False
        self.last_used = 0
        self.arrive = 0.0
        self.done = False


def pct(v, q):
    if not v:
        return 0.0
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def simulate(agents=256, policy="baseline", seats=SEATS, wave=0, rounds=4, gen=48, prompt=200, tool=40, tool_wait_ms=0, heavy=False,
             capture=True, cal="mid", thermal=1.0, resid="xfer", resid_xfer_ms=None, seed=0, overrides=None, first_step_agents=2):
    P = dict(BASE)
    P.update(POLICIES[policy])
    if overrides:
        P.update(overrides)
    A, B, C = CAL[cal]
    rng = random.Random(seed)
    jitter = 0.03 if seed else 0.0          # seed 0: deterministic; other seeds: 3 % log-normal step-time noise, shuffled start order
    ags = [Agent(i) for i in range(agents)]
    start_order = list(range(agents))
    if seed:
        rng.shuffle(start_order)
    resid_step = RESID_STEP_MS.get(agents, 0.0) if (seats and resid == "step") else 0.0
    resid_x = (resid_xfer_ms or 0.0) if (seats and resid == "xfer") else 0.0

    def tool_wait(i, t):                    # seconds between the end of turn t and the next submission
        if tool_wait_ms <= 0:
            return 0.0
        if heavy:                           # heavy tail: log-normal, median = tool_wait_ms, sigma 1.5 (p99 ~ 33x median), capped at 60 s
            return min(60.0, tool_wait_ms / 1e3 * math.exp(rng.gauss(0.0, 1.5)))
        return (tool_wait_ms + (i * 37 + t * 11) % (tool_wait_ms // 2 + 1)) / 1e3

    def submit(a, now):
        t = a.turn
        a.job, a.t_submit = True, now
        a.pending = prompt + (a.id % 7) * 13 if t == 0 else tool + (a.id + 3 * (t - 1)) % 9 + 1
        a.target, a.tokens, a.decoding = gen + (a.id + t) % 5, 0, False
        a.seated = a.parked = False
        a.incoming = 0
        # generate(): the state starts coming back if a buffer is free (never by pushing another state out)
        if a.len > 0 and not a.resident and free_bufs[0] > 0 and seats:
            make_resident(a, ())

    st = dict(steps=0, busy=0.0, dec_rows=0, pre_rows=0, parks=0, rotations=0, evictions=0, reloads=0, generated=0, xfers_step=0)
    park_waits, ttfts, ttft0, turns = [], [], [], []
    free_bufs = [seats if seats else 10 ** 9]
    clock = [0]
    step_ema = [0.0]

    def evict(a):
        a.resident, a.host = False, True
        free_bufs[0] += 1
        st["evictions"] += 1
        st["xfers_step"] += 1

    def make_resident(a, keep):
        if a.resident:
            return
        if free_bufs[0] == 0:
            v = min((x for x in ags if x.resident and x not in keep), key=lambda x: x.last_used)
            evict(v)
        free_bufs[0] -= 1
        if a.host:
            a.host = False
            st["reloads"] += 1
            st["xfers_step"] += 1
        a.resident = True
        clock[0] += 1
        a.last_used = clock[0]

    def quantum_tokens():
        if P["quantum"] != "dyn":
            return P["quantum"]
        # swap-aware: a rotation costs SWAP_MS for a step that all `seats` rows share; a slice of q tokens is worth
        # q * step_ms / seats of GPU time; keep the cost under dyn_f of the slice
        step_ms = step_ema[0] or 150.0
        return max(8, min(256, math.ceil(seats * SWAP_MS / (P["dyn_f"] * step_ms))))

    cycle_ema = [0.0]                       # for max_wait '2x': smoothed park wait of the contexts seated so far

    def rotate(now):
        act = [a for a in ags if a.job]
        seated = sorted((a for a in act if a.seated), key=lambda a: (a.run_since, a.id))
        parked = [a for a in act if a.parked]
        fresh = [a for a in act if not a.seated and not a.parked]
        incoming = next((a for a in parked if a.incoming), None)
        if P["order"] == "park":
            queue = sorted(parked, key=lambda a: (a.park_since, a.id)) + sorted(fresh, key=lambda a: (a.t_submit, a.id))
        else:
            def score(a):
                return (now - a.t_submit) + (P["w_tool"] if a.turn > 0 else 0.0) + (P["w_res"] if a.resident else 0.0)
            queue = sorted(parked + fresh, key=lambda a: (-score(a), a.id))

        def seat(a):
            if a.parked:
                w = now - a.park_since
                park_waits.append(w)
                cycle_ema[0] = w if cycle_ema[0] == 0 else 0.95 * cycle_ema[0] + 0.05 * w
            a.parked, a.incoming, a.seated, a.run_since, a.run_tokens = False, 0, True, now, 0
            seated.append(a)

        def park(a):
            if not a.parked:
                a.parked, a.park_since = True, now
                st["parks"] += 1
            a.seated = False

        if incoming is not None:
            if not seated or incoming.incoming == 2:
                seat(incoming)
            else:                           # prefetch_if_free: the buffer the pushed-out state left is free
                if incoming.len == 0 or incoming.resident or free_bufs[0] > 0:
                    if incoming.len > 0:
                        make_resident(incoming, ())
                    incoming.incoming = 2
            if not incoming.seated:
                for a in queue:
                    park(a)
                return
            queue.remove(incoming)
        qi = 0
        while qi < len(queue) and len(seated) < seats:
            seat(queue[qi])
            qi += 1
        q_tok = quantum_tokens()
        max_wait = P["max_wait"]
        if max_wait == "2x":                # adaptive bound: twice the smoothed wait, never under 30 s
            max_wait = max(30.0, 2.0 * cycle_ema[0]) if cycle_ema[0] > 0 else INF
        just = set()
        while qi < len(queue):
            head = queue[qi]
            waited = (now - (head.park_since if P["order"] == "park" else head.t_submit)) if (head.parked or P["order"] != "park") else 0.0
            cand = [v for v in seated if v not in just and (v.run_tokens >= q_tok or (waited >= max_wait and v.run_tokens >= P["min_run"]))
                    and not (P["protect"] and v.pending == 0 and v.target - v.tokens <= P["protect"])]
            if not cand:
                break
            v = cand[0] if P["victim"] == "longest" else max(cand, key=lambda x: (x.pending + x.target - x.tokens, -x.id))
            seated.remove(v)
            park(v)
            st["rotations"] += 1
            if P["protocol"] == "baseline":
                if v.resident:
                    evict(v)                # evict_state(): the state leaves at once
                if not seated:
                    seat(head)
                    qi += 1
                else:
                    park(head)
                    head.incoming = 1
                break                       # one head per rotate()
            seat(head)                      # direct: same rotate(), the step brings the state in (LRU victim leaves)
            just.add(head)
            qi += 1
        for a in queue[qi:]:
            park(a)

    # ---- main loop ------------------------------------------------------------------------------------------------
    now = 0.0
    arrivals = []                           # (time, order, agent)
    order_ctr = [0]

    def arrive_at(a, t):
        order_ctr[0] += 1
        arrivals.append((t, order_ctr[0], a))

    width = wave if wave > 0 else agents
    next_first = 0

    def start_wave():
        nonlocal next_first
        # the agent threads start one after the other: the scheduler's first step finds only the first of them
        # (first_step_agents, calibrated on the step counts of the ref runs), the others are there for the second
        for k, i in enumerate(start_order[next_first:next_first + width]):
            arrive_at(ags[i], now if k < first_step_agents else now + 1e-4)
        next_first += width

    start_wave()
    wave_live = min(width, agents)
    while True:
        arrivals.sort(key=lambda x: (x[0], x[1]))
        while arrivals and arrivals[0][0] <= now:
            _, _, a = arrivals.pop(0)
            submit(a, now if a.turn == 0 else a.arrive)
        st["xfers_step"] = 0
        if seats:
            rotate(now)
        run = [a for a in ags if a.job and (a.seated or not seats)]
        dec = [a for a in run if a.decoding]
        pre = sorted((a for a in run if not a.decoding and a.pending > 0), key=lambda a: (a.last_served, a.id))
        if not dec and not pre:
            if not arrivals:
                if next_first < agents and wave_live == 0:
                    start_wave()
                    wave_live = min(width, agents - (next_first - width))
                    continue
                if any(a.job for a in ags):
                    raise RuntimeError("stalled with jobs left")
                break
            now = max(now, min(x[0] for x in arrivals))
            continue
        parts = {}
        if pre:
            budget = min(N_BATCH - len(dec), PREFILL_CHUNK if dec else N_BATCH)
            share = max(1, budget // len(pre))
            for ps in (0, 1):
                for a in pre:
                    if budget <= 0:
                        break
                    n = min(a.pending - parts.get(a.id, 0), budget, share if ps == 0 else budget)
                    if n > 0:
                        parts[a.id] = parts.get(a.id, 0) + n
                        budget -= n
        n_pre = sum(parts.values())
        stepping = dec + [a for a in pre if parts.get(a.id, 0) > 0]
        for a in stepping:
            make_resident(a, stepping)
            clock[0] += 1
            a.last_used = clock[0]
        dur = thermal * (A + B * len(dec) + C * n_pre) + resid_step + resid_x * st["xfers_step"]
        if jitter:
            dur *= math.exp(rng.gauss(0.0, jitter))
        with_logits = len(dec) + sum(1 for a in pre if parts.get(a.id, 0) == a.pending)
        post = POST_BASE_MS + (POST_ROW_MS * with_logits if capture else 0.0)
        now += (dur + post) / 1e3
        st["steps"] += 1
        st["busy"] += dur / 1e3
        st["dec_rows"] += len(dec)
        st["pre_rows"] += n_pre
        step_ema[0] = dur if step_ema[0] == 0 else 0.9 * step_ema[0] + 0.1 * dur
        tick = st["steps"]
        for a in stepping:
            a.last_served = tick
            got = False
            if a.decoding:
                a.len += 1
                got = True
            else:
                n = parts[a.id]
                a.pending -= n
                a.len += n
                got = a.pending == 0
            if not got:
                continue
            if a.tokens == 0:
                ttfts.append(now - a.t_submit)
                if a.turn == 0:
                    ttft0.append(now - a.t_submit)
            a.tokens += 1
            a.run_tokens += 1
            st["generated"] += 1
            if a.tokens >= a.target:        # finish(): the seat is free, the state stays where it is
                turns.append(now - a.t_submit)
                a.job = a.decoding = a.seated = a.parked = False
                a.incoming = 0
                a.turn += 1
                if a.turn >= rounds:        # release(): measured evictions (223 for 224 seatings at 64 agents) say the
                    a.done = True           # buffer is not handed back here; the state leaves when a step needs the buffer
                    wave_live -= 1
                else:
                    a.arrive = now + tool_wait(a.id, a.turn - 1) + 1e-9 * a.id
                    arrive_at(a, a.arrive)
            else:
                a.decoding = True
    wall = now
    n = max(1, st["steps"])
    return dict(agents=agents, policy=policy, seed=seed, tool_wait_ms=tool_wait_ms, heavy=int(heavy), cal=cal, resid=resid,
                tok_s=st["generated"] / wall, wall_s=wall, generated=st["generated"], steps=st["steps"], dec=st["dec_rows"] / n, pre=st["pre_rows"] / n,
                step_ms=st["busy"] * 1e3 / n, parks=st["parks"], rotations=st["rotations"], evictions=st["evictions"], reloads=st["reloads"],
                park_total=sum(park_waits), park_mean=statistics.fmean(park_waits) if park_waits else 0.0,
                park_p50=pct(park_waits, 0.5), park_p95=pct(park_waits, 0.95), park_p99=pct(park_waits, 0.99), park_max=max(park_waits, default=0.0),
                ttft_p50=pct(ttfts, 0.5), ttft_p95=pct(ttfts, 0.95), ttft_p99=pct(ttfts, 0.99), ttft_max=max(ttfts, default=0.0),
                ttft_turn0_max=max(ttft0, default=0.0), turn_p50=pct(turns, 0.5), turn_p95=pct(turns, 0.95), turn_max=max(turns, default=0.0))


def calibrate_xfer(agents, cal="mid", **kw):
    """ms per simulated state transfer such that the baseline pays the measured per-step residual in total."""
    r = RESID_STEP_MS.get(agents, 0.0)
    b = simulate(agents=agents, policy="baseline", cal=cal, resid="none", **kw)
    # never under XFER_FLOOR_MS: what one transfer costs when the step waits for it (sync_* runs: 2.38 s / 739 waits)
    return max(XFER_FLOOR_MS, r * b["steps"] / max(1, b["evictions"] + b["reloads"]))


VAL_KEYS = ["tok_s", "wall_s", "steps", "dec", "pre", "step_ms", "parks", "rotations", "evictions", "reloads", "park_total", "park_max", "ttft_max"]


def cmd_validate(out_dir):
    rows = []
    runs = [("ref64", dict(agents=64, wave=32, seats=0, thermal=THERMAL["ref64"])),
            ("ref128", dict(agents=128, wave=32, seats=0, thermal=THERMAL["ref128"])),
            ("ref256", dict(agents=256, wave=32, seats=0, thermal=THERMAL["ref256"])),
            ("seats64", dict(agents=64, thermal=THERMAL["seats64"])),
            ("seats128", dict(agents=128)),
            ("seats256", dict(agents=256)),
            ("tool64", dict(agents=64, rounds=6, tool_wait_ms=300, capture=False))]
    for name, kw in runs:
        for resid in (["none"] if name.startswith("ref") else ["none", "step"]):
            s = simulate(policy="baseline", resid=resid, **kw)
            m = MEASURED[name]
            for k in VAL_KEYS:
                if k not in m:
                    continue
                err = (s[k] - m[k]) / m[k] * 100 if m[k] else (0.0 if s[k] == 0 else float("nan"))
                rows.append(dict(run=name, residual=resid, metric=k, measured=m[k], simulated=round(s[k], 2), error_pct=round(err, 1)))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "validation.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    cur = None
    for r in rows:
        if (r["run"], r["residual"]) != cur:
            cur = (r["run"], r["residual"])
            print(f"\n== {r['run']} (SIMULATED vs measured; residual={r['residual']})")
        print(f"  {r['metric']:11s} measured {r['measured']:>9}  simulated {r['simulated']:>9}  {r['error_pct']:+6.1f} %")


OUT_KEYS = ["tok_s", "wall_s", "steps", "dec", "pre", "step_ms", "parks", "rotations", "evictions", "reloads", "park_mean", "park_p50", "park_p95", "park_p99",
            "park_max", "ttft_p50", "ttft_p95", "ttft_p99", "ttft_max", "ttft_turn0_max", "turn_p50", "turn_p95", "turn_max"]
WORKLOADS = {"test": dict(), "tool300": dict(rounds=6, tool_wait_ms=300, capture=False), "toolheavy": dict(rounds=6, tool_wait_ms=300, heavy=True, capture=False)}


def cmd_compare(out_dir, seeds, policies=None, variants=(("mid", "xfer"), ("mid", "step"), ("lowc", "xfer"), ("highc", "xfer"))):
    os.makedirs(out_dir, exist_ok=True)
    raw, summ = [], []
    for cal, resid in variants:
        for wl, wkw in WORKLOADS.items():
            if (cal, resid) != variants[0] and wl != "test":
                continue                    # sensitivity variants: the test workload only
            for n in (64, 128, 256):
                xms = calibrate_xfer(n, cal=cal) if resid == "xfer" else None   # on the test workload's baseline, reused for the others
                for pol in (policies or POLICIES):
                    rs = [dict(simulate(agents=n, policy=pol, cal=cal, resid=resid, resid_xfer_ms=xms, seed=s, **wkw), workload=wl) for s in seeds]
                    raw += rs
                    row = dict(workload=wl, agents=n, policy=pol, cal=cal, resid=resid, seeds=len(seeds))
                    for k in OUT_KEYS:
                        v = [r[k] for r in rs]
                        row[k] = round(statistics.fmean(v), 2)
                        row[k + "_min"], row[k + "_max"] = round(min(v), 2), round(max(v), 2)
                    summ.append(row)
    with open(os.path.join(out_dir, "policy_runs.csv"), "w", newline="") as f:
        keys = ["workload", "agents", "policy", "cal", "resid", "seed"] + OUT_KEYS
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in raw:
            w.writerow({k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in keys})
    with open(os.path.join(out_dir, "policy_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    return summ


def show(summ, workload, agents, cal="mid", resid="xfer"):
    print(f"\n== SIMULATED, workload {workload}, {agents} agents, calibration {cal}, residual {resid} (mean over seeds; [min..max] for tok/s, park p95/max)")
    print(f"{'policy':20s} {'tok/s':>7s} {'range':>13s} {'dec/step':>8s} {'evict':>6s} {'reload':>6s} {'rot':>5s} | park {'p50':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s} {'max range':>13s} | ttft {'p50':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s} | turn {'p50':>6s} {'p95':>6s} {'max':>6s}")
    for r in summ:
        if (r["workload"], r["agents"], r["cal"], r["resid"]) != (workload, agents, cal, resid):
            continue
        print(f"{r['policy']:20s} {r['tok_s']:7.1f} {r['tok_s_min']:6.1f}..{r['tok_s_max']:<5.1f} {r['dec']:8.2f} {r['evictions']:6.0f} {r['reloads']:6.0f} {r['rotations']:5.0f} |      "
              f"{r['park_p50']:6.1f} {r['park_p95']:6.1f} {r['park_p99']:6.1f} {r['park_max']:6.1f} {r['park_max_min']:6.1f}..{r['park_max_max']:<5.1f} |      "
              f"{r['ttft_p50']:6.1f} {r['ttft_p95']:6.1f} {r['ttft_p99']:6.1f} {r['ttft_max']:6.1f} |      {r['turn_p50']:6.1f} {r['turn_p95']:6.1f} {r['turn_max']:6.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["validate", "compare", "one"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "native_cuda", "sched_sim"))
    ap.add_argument("--agents", type=int, default=256)
    ap.add_argument("--policy", default="baseline", choices=list(POLICIES))
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--tool-wait-ms", type=int, default=0)
    ap.add_argument("--heavy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5, help="compare: seed 0 (deterministic) plus this many - 1 jittered ones")
    ap.add_argument("--cal", default="mid", choices=list(CAL))
    ap.add_argument("--resid", default="xfer", choices=["xfer", "step", "none"])
    a = ap.parse_args()
    if a.cmd == "validate":
        cmd_validate(a.out)
    elif a.cmd == "one":
        xms = calibrate_xfer(a.agents, cal=a.cal) if a.resid == "xfer" else None
        r = simulate(agents=a.agents, policy=a.policy, rounds=a.rounds, tool_wait_ms=a.tool_wait_ms, heavy=a.heavy, seed=a.seed, cal=a.cal, resid=a.resid, resid_xfer_ms=xms)
        print("SIMULATED " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    else:
        summ = cmd_compare(a.out, list(range(a.seeds)))
        for wl in WORKLOADS:
            for n in (64, 128, 256):
                show(summ, wl, n)
        show(summ, "test", 256, "mid", "step")
        show(summ, "test", 256, "lowc", "xfer")
        show(summ, "test", 256, "highc", "xfer")
        print(f"\nwritten: {os.path.normpath(a.out)}/policy_summary.csv, policy_runs.csv (ALL SIMULATED)")


if __name__ == "__main__":
    main()
