#!/usr/bin/env python3
"""Seat count and tool-wait seat policy: VRAM arithmetic and a trace-driven simulation. CPU only, single process.

EVERY NUMBER THE SIMULATION PRINTS IS SIMULATED. Nothing here touches the GPU, the engine or the scheduler source.

  scripts/seat_plan.py plan        VRAM / host RAM table (arithmetic)          -> vram_plan.csv, vram_kv_share.csv
  scripts/seat_plan.py classes     tool-call classes per trace turn (no text)  -> tool_classes_p32.json (needs the call CSV)
  scripts/seat_plan.py validate    simulator against the two measured points   -> validation.csv
  scripts/seat_plan.py grid        agents x seats (today's policy)             -> grid.csv, rows_hist.csv
  scripts/seat_plan.py policy      tool-wait seat policies                     -> policy.csv
  scripts/seat_plan.py test        predictions for the proposed 20-minute GPU runs -> gpu_test_predictions.csv
  scripts/seat_plan.py one --agents 128 --seats 32 --policy c --thr 1.0
Output directory: results/native_cuda/seat_plan/ (see its README.md and docs/seat-count-and-work-conserving.md).

Scheduler model (src/scheduler/scheduler.cpp: rotate / step / finish; the rotation part is copied from the validated
simulator scripts/sched_sim.py of branch vcm2 and adapted to traces):
  * a step = one token for every seated decoding context + prompt rows for seated prefilling ones (budget
    min(n_batch - decoders, 256 if anybody decodes else n_batch), equal shares, remainder in (last_served, id) order)
  * rotate(): queue = parked by park_since, then new jobs by submit time; seated in order while seats (and KV pages) are
    free; else the head may push out the longest-running seated context that generated >= 64 tokens since seated, or
    anybody once the head has waited 60 s; the pushed-out context goes to the back, its state leaves at once, the head
    is "incoming" and seated two steps later, nobody else is seated meanwhile
  * finish(): TODAY the seat is free the moment a turn ends (the agent is in a tool call or done); the next turn is a
    new job at the back of the queue. The recurrent state stays in its buffer until a step needs the buffer (least
    recently used leaves: "lazy"), or leaves at once if others are parked and no buffer is free (state_evict_idle)
  * seats = state buffers; KV pages of contexts outside the step stay in the pool until room is needed (LRU, whole
    context to the host tier) and come back when the context is seated
Tool-wait policies (--policy):
  today      release at the end of every turn, lazy state eviction (scheduler default)
  today_idle the same with state_evict_idle
  a          keep the seat during every tool wait (given up only to a queue head that has waited 60 s)
  b          release at once on every tool wait, the state goes to the host at once
  c          release only when a runnable agent waits for a seat AND predicted remaining tool wait > --thr seconds;
             the state leaves at once
  d          c with lazy state eviction
Predictors of the remaining tool wait (--pred), all from information the runtime has when it decides:
  class      prior per command class (median remaining given class and time already waited; `sleep N`: N - waited),
             priors from the OTHER load jobs (p8, p16, switches), never from the replayed job
  ewma       per agent, exponential mean of its past call durations (weight 0.3); past it: as long again as waited
  oracle     the true remaining wait (not implementable; upper bound of what prediction can give)
Not modelled: sequence-id fragmentation / defragment(), agent-side time between turns that is not tool time, GPU
temperature, the host tier's own capacity, SSD (never a swap target here).
"""
import argparse, bisect, collections, csv, heapq, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", "native_cuda", "seat_plan")
TRACE = os.path.join(ROOT, "tests", "data", "traces", "load_default_p32.trace.json")
CALLS_CSV = os.path.expanduser("~/git/housho/results/official_benchmarks/dev_load_switches/_analysis/tool_wait_calls.csv")
INF = float("inf")
GIB, MIB, KIB = 1024.0 ** 3, 1024.0 ** 2, 1024.0

# ---- memory constants (given / measured) --------------------------------------------------------------------------
WEIGHTS_GIB = 61.9
WORKSPACE_GIB = 1.5
STATE_MIB = 58.6                 # recurrent state per seat
KV_KIB_POS = 4.8                 # KV pages per position
GRAPH_MIB, GRAPH_CACHE = 14.5, 64
OTHER_PROC_GIB = 0.4
DEVICE_GIB = 80.0
MEAS_SEATS, MEAS_POOL_GIB, MEAS_PROC_GIB = 48, 12.0, 79.0     # measured process VRAM, near the limit
SYS_PREFIX = 2152
HOST_RAM_GB = 125.0
SWAP_ONE_WAY_MS = 3.3            # state GPU<->host, measured (synthetic)
PCIE_GIB_S = STATE_MIB / 1024.0 / (SWAP_ONE_WAY_MS / 1e3)     # 17.3 GiB/s; ASSUMED to hold for KV pages too
KV_OUT_OLD_GIB_S = 4.4           # older measurement of KV GPU->host (docs/scaling-next-steps.md); sensitivity only

# ---- step-time models ---------------------------------------------------------------------------------------------
# real: 37.3 ms + 1.79 ms per decoding row (measured 8..32 rows) + c ms per prompt row (1.5..1.9 measured)
#   hi:  ms per decoding row ABOVE 32 rows. NOT MEASURED. 'lin' = 1.79 (extrapolation), 'pess' = 2 x 1.79 (assumption)
REAL = dict(A=37.3, B=1.79, C=1.7, post=0.1, post_row=0.0, n_batch=1024)
HI = {"lin": 1.79, "pess": 3.58}
# synthetic engine-level runs (results/native_cuda/vcm3_engine_run2, older kernels, 83 C): sched_sim.py calibration
SYN = dict(A=59.0, B=1.06, C=1.25, post=1.3, post_row=0.313, n_batch=2048)


def pct(v, q):
    if not v:
        return 0.0
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ==== 1. VRAM plan =================================================================================================
def pool_gib(seats, graphs):
    """KV pool that keeps the process at the measured 79.0 GiB. The 0.85 GiB the measured point leaves unexplained is
    kept as fixed overhead; step graphs (64 x 14.5 MiB) are ASSUMED to come on top of it."""
    fixed = MEAS_PROC_GIB - MEAS_POOL_GIB - MEAS_SEATS * STATE_MIB / 1024.0      # weights + workspace + unexplained
    return MEAS_PROC_GIB - fixed - seats * STATE_MIB / 1024.0 - (GRAPH_MIB * GRAPH_CACHE / 1024.0 if graphs else 0.0)


def positions(gib):
    return int(gib * GIB / (KV_KIB_POS * KIB))


def cmd_plan(out):
    os.makedirs(out, exist_ok=True)
    unexplained = MEAS_PROC_GIB - WEIGHTS_GIB - WORKSPACE_GIB - MEAS_POOL_GIB - MEAS_SEATS * STATE_MIB / 1024.0
    print(f"ARITHMETIC. unexplained at the measured point: {unexplained:.3f} GiB; PCIe rate from the state swap: {PCIE_GIB_S:.1f} GiB/s")
    rows, share = [], []
    for n in (16, 24, 32, 48, 64):
        r = dict(seats=n, states_gib=round(n * STATE_MIB / 1024.0, 3))
        for g in (0, 1):
            p = pool_gib(n, g)
            r[f"pool_gib_graphs{g}"] = round(p, 2)
            r[f"positions_graphs{g}"] = positions(p)
        for L in (12000, 24000, 40000):
            r[f"seated_contexts_that_fit_{L // 1000}k"] = positions(pool_gib(n, 1)) // (L - SYS_PREFIX)
        rows.append(r)
        for N in (64, 128, 256):
            for L in (12000, 24000, 40000):
                need = N * (L - SYS_PREFIX) + SYS_PREFIX
                for g in (0, 1):
                    pos = positions(pool_gib(n, g))
                    host_pos = max(0, need - pos)
                    share.append(dict(seats=n, agents=N, mean_ctx=L, graphs=g, kv_need_gib=round(need * KV_KIB_POS / MIB, 2),
                                      host_share_pct=round(100.0 * host_pos / need, 1), kv_host_gib=round(host_pos * KV_KIB_POS / MIB, 2),
                                      states_host_gib=round(max(0, N - n) * STATE_MIB / 1024.0, 2),
                                      host_ram_gib=round(host_pos * KV_KIB_POS / MIB + max(0, N - n) * STATE_MIB / 1024.0, 2),
                                      seats_usable=min(n, pos // (L - SYS_PREFIX))))
    for name, rs in (("vram_plan.csv", rows), ("vram_kv_share.csv", share)):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    print("seats states_GiB | pool GiB / positions, no graphs | with graphs | seated contexts that fit (with graphs) at 12k / 24k / 40k")
    for r in rows:
        print(f"{r['seats']:5d} {r['states_gib']:10.2f} | {r['pool_gib_graphs0']:6.2f} {r['positions_graphs0']:9d} | {r['pool_gib_graphs1']:6.2f} {r['positions_graphs1']:9d} |"
              f" {r['seated_contexts_that_fit_12k']:4d} {r['seated_contexts_that_fit_24k']:4d} {r['seated_contexts_that_fit_40k']:4d}")
    print("\nKV on the host tier, % (with graphs) and host RAM for KV + evicted states, GiB")
    print("seats | " + " | ".join(f"{N} agents: 12k  24k  40k" for N in (64, 128, 256)))
    for n in (16, 24, 32, 48, 64):
        cells = []
        for N in (64, 128, 256):
            c = [s for s in share if s["seats"] == n and s["agents"] == N and s["graphs"] == 1]
            cells.append("  ".join(f"{s['host_share_pct']:4.0f}%/{s['host_ram_gib']:5.1f}" for s in c))
        print(f"{n:5d} | " + " | ".join(cells))


# ==== tool-call classes (derived once from the call CSV; no command text is kept) ==================================
def cmd_classes(out):
    tr = json.load(open(TRACE))
    by, prior = collections.defaultdict(list), collections.defaultdict(list)
    for r in csv.DictReader(open(CALLS_CSV)):
        d = float(r["dur_s"])
        cat = r["cat"]
        if r["job"] == "load_default_p32":
            by[r["session"]].append((float(r["t"]), d, cat, float(r["sleep_s"] or 0)))
        elif not r["job"].endswith("_p1"):
            prior[cat].append(round(d, 3))
    tot = {s: sum(c[1] for c in v) for s, v in by.items()}
    sessions = {}
    worst = 0.0
    for a in tr["sessions"]:
        ts = sum(t["tool_s"] for t in a["turns"])
        err, s = min((abs(ts - v), s) for s, v in tot.items())
        worst = max(worst, err)
        turns = [[] for _ in a["turns"]]
        for t, d, cat, sl in sorted(by[s]):
            k = -1
            for j, u in enumerate(a["turns"]):          # same rule as extract_trace.py
                if u["end_s"] <= t + 0.05:
                    k = j
            if k >= 0:
                turns[k].append([cat, round(d, 3), round(sl, 1)])
        sessions[a["id"]] = turns
    res = {"note": "derived from tool_wait_calls.csv: class, duration, sleep argument per call; no command text",
           "match_error_s_max": round(worst, 4), "prior_jobs": "load_default_p8/p16, load_switches_p8/p16/p32",
           "prior": {k: sorted(v) for k, v in prior.items()}, "sessions": sessions}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tool_classes_p32.json"), "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print(f"tool_classes_p32.json: {len(sessions)} sessions, worst session match error {worst:.4f} s, prior calls {sum(len(v) for v in prior.values())}")


# ==== workloads ====================================================================================================
class Job:
    __slots__ = ("prompt", "gen", "calls", "tool", "reset", "first")

    def __init__(self, prompt, gen, calls=(), reset=-1, first=False):
        self.prompt, self.gen, self.calls, self.reset, self.first = prompt, gen, list(calls), reset, first
        self.tool = sum(c[1] for c in self.calls)


def trace_jobs(n_agents, stagger=7.0, tool_scale=1.0, base=0):
    """The 27 sessions of the 32-agent job (or its first `base`), repeated (copy r starts r * stagger later), cut to n_agents."""
    tr = json.load(open(TRACE))
    cls_path = os.path.join(OUT, "tool_classes_p32.json")
    cls = json.load(open(cls_path)) if os.path.exists(cls_path) else None
    ses = tr["sessions"][:base] if base else tr["sessions"]
    out = []
    for i in range(n_agents):
        s = ses[i % len(ses)]
        jobs = []
        for k, t in enumerate(s["turns"]):
            if "compact" in t:      # the rebuild: context released, a new one evaluates the rebuilt text (prefix reused)
                jobs.append(Job(t["compact"]["evaluated"], 0, reset=t["compact"]["reused"]))
            calls = cls["sessions"][s["id"]][k] if cls else []
            if not calls or abs(sum(c[1] for c in calls) - t["tool_s"]) > 0.01:
                calls = [["other", t["tool_s"], 0.0]] if t["tool_s"] > 0 else []
            if k + 1 == len(s["turns"]):
                calls = []
            jobs.append(Job(t["prompt"], t["gen"], [[c[0], c[1] * tool_scale, c[2] * tool_scale] for c in calls], first=(k == 0)))
        out.append((s["start_s"] + (i // len(ses)) * stagger, jobs))
    return out, (cls or {}).get("prior", {}), tr


def synth_jobs(n_agents, rounds=4, gen=48, prompt=200, tool=40):
    """tests/vcm3_engine_check.cpp: prompt 200 + (i % 7) * 13, later turns 40..48 tool tokens + 1, 48..52 generated."""
    out = []
    for i in range(n_agents):
        jobs = [Job(prompt + (i % 7) * 13 if t == 0 else tool + (i + 3 * (t - 1)) % 9 + 1, gen + (i + t) % 5) for t in range(rounds)]
        out.append((0.0 if i < 2 else 1e-4, jobs))
    return out


class Predictor:
    def __init__(self, kind, prior):
        self.kind, self.prior = kind, prior
        self.all = sorted(x for v in prior.values() for x in v)

    def remaining(self, a, now):
        """Predicted seconds until agent a (in a tool wait since a.tool_t0) submits its next turn."""
        e = now - a.tool_t0
        if self.kind == "oracle":
            return max(0.0, a.tool_end - now)
        if not a.calls:
            return 0.0                                   # no call issued (rebuild followed by the turn itself)
        if self.kind == "ewma":
            p = a.ewma if a.ewma is not None else 0.1    # per-call mean so far; the wait is that times the calls of the turn
            p *= len(a.calls)
            return p - e if e < p else e                 # overdue: as long again as it has lasted
        off = 0.0                                        # class prior on the call that is running now
        for cat, d, sl in a.calls:
            if off + d > e or (cat, d, sl) == tuple(a.calls[-1]):
                ec = max(0.0, e - off)
                if cat == "sleep" and sl > ec:
                    return sl - ec
                D = self.prior.get(cat) or self.all
                i = bisect.bisect_right(D, ec)
                return (D[(i + len(D)) // 2] - ec) if i < len(D) else ec
            off += d
        return 0.0


class Agent:
    __slots__ = ("id", "start", "jobs", "ji", "job", "own", "shared", "pending", "gen_left", "decoding", "t_submit", "seated", "parked", "park_since",
                 "incoming", "incoming_since", "run_tokens", "last_served", "st", "kv_gpu", "q_since", "q_wait", "got_first", "tool_t0", "tool_end",
                 "calls", "ewma", "end", "hold_since", "own_end")

    def __init__(self, i, start, jobs):
        self.id, self.start, self.jobs, self.ji, self.job = i, start, jobs, 0, None
        self.own = self.shared = self.pending = self.gen_left = 0
        self.decoding = self.seated = self.parked = False
        self.incoming = 0
        self.t_submit = self.park_since = self.incoming_since = self.q_since = self.q_wait = self.tool_t0 = self.tool_end = self.hold_since = 0.0
        self.run_tokens = self.last_served = self.own_end = 0
        self.st = 0                 # recurrent state: 0 none, 1 in a GPU buffer, 2 on the host
        self.kv_gpu = True          # KV pages in the GPU pool (False: on the host tier)
        self.got_first = False
        self.calls, self.ewma, self.end = [], None, None


def simulate(work, seats=32, bufs=None, policy="today", thr=1.0, pred="class", prior=None, model=REAL, hi="lin", pool_pos=None, kv_scale=1.0,
             quantum_tok=64, max_wait=60.0, xfer_ms=SWAP_ONE_WAY_MS, kv_gib_s=PCIE_GIB_S, snapshot=True, synth=False, label="", time_limit=0.0, incoming_timeout=2.0):
    """seats = 0: no seat limit (bufs state buffers, default 48)."""
    A_, B_, C_, POST, POST_ROW, N_BATCH = model["A"], model["B"], model["C"], model["post"], model["post_row"], model["n_batch"]
    B_HI = HI[hi]
    n_seats = seats if seats else 10 ** 9
    n_bufs = bufs or (seats if seats else 48)
    hold = policy in ("a", "c", "d")
    P = Predictor(pred, prior or {})
    ags = [Agent(i, s, j) for i, (s, j) in enumerate(work)]
    seated, queue, fresh = [], collections.deque(), []          # seated holds running contexts AND seat holders in a tool wait
    res_lru, kv_lru = collections.OrderedDict(), collections.OrderedDict()
    arrivals = [(a.start, a.id, a) for a in ags]
    heapq.heapify(arrivals)
    snap = [not snapshot]            # system-prefix snapshot parked
    snap_wait = []
    st = collections.Counter()
    fl = collections.defaultdict(float)
    dec_hist = collections.Counter()
    seat_waits, ttfts, park_waits = [], [], []
    pool = [0.0]
    pool_cap = pool_pos if pool_pos else INF
    kv_bytes_pos = KV_KIB_POS * KIB * kv_scale
    xfer = [0.0]                     # ms of transfers charged to the next step
    incoming = [None]
    ctx_samples = []

    # ---- recurrent states --------------------------------------------------------------------------------------
    def evict_state(a):
        if a.st == 1:
            a.st = 2
            del res_lru[a.id]
            st["state_out"] += 1
            xfer[0] += xfer_ms

    def make_resident(a, may_evict=True):
        if a.st == 1:
            res_lru.move_to_end(a.id)
            return True
        if len(res_lru) >= n_bufs:
            if not may_evict:
                return False
            v = None
            for x in res_lru.values():          # least recently used that holds no seat; else a seat holder in a tool wait
                if not x.seated:
                    v = x
                    break
            if v is None:
                v = next((x for x in res_lru.values() if x.job is None), None) or next(iter(res_lru.values()))
                st["state_evicted_from_holder"] += 1
            evict_state(v)
        if a.st == 2:
            st["state_in"] += 1
            xfer[0] += xfer_ms
        a.st = 1
        res_lru[a.id] = a
        return True

    # ---- KV pages ----------------------------------------------------------------------------------------------
    def kv_room(need, keep):
        while pool[0] + need > pool_cap:
            v = next((x for x in kv_lru.values() if not x.seated and x is not keep), None)
            if v is None:
                v = next((x for x in kv_lru.values() if x.job is None and x is not keep), None)
            if v is None:
                st["kv_overcommit_steps"] += 1
                return
            del kv_lru[v.id]
            v.kv_gpu = False
            pool[0] -= v.own
            b = v.own * kv_bytes_pos
            fl["kv_out_gib"] += b / GIB
            st["kv_evictions"] += 1
            xfer[0] += b / GIB / kv_gib_s * 1e3

    def kv_touch(a, grow):
        if not a.kv_gpu:
            kv_room(a.own + grow, a)
            a.kv_gpu = True
            pool[0] += a.own
            b = a.own * kv_bytes_pos
            fl["kv_in_gib"] += b / GIB
            st["kv_restores"] += 1
            xfer[0] += b / GIB / kv_gib_s * 1e3
        elif grow and pool[0] + grow > pool_cap:
            kv_room(grow, a)
        kv_lru[a.id] = a
        kv_lru.move_to_end(a.id)
        a.own += grow
        pool[0] += grow

    def drop_context(a):
        if a.kv_gpu:
            pool[0] -= a.own
        kv_lru.pop(a.id, None)
        if a.st == 1:
            del res_lru[a.id]
        a.st, a.own, a.shared, a.kv_gpu = 0, 0, 0, True

    # ---- jobs --------------------------------------------------------------------------------------------------
    def submit(a, now):
        j = a.jobs[a.ji]
        if time_limit and now >= time_limit:    # trace_replay --time-limit: no turn starts after it
            a.end = now
            if a.seated:
                seated.remove(a)
                a.seated = False
            drop_context(a)
            return
        if j.first and snapshot and not snap[0] and st["prefix_evals"] >= 2:
            snap_wait.append(a)                 # as measured: all sessions but the first two found the snapshot
            return
        a.job, a.t_submit, a.got_first, a.decoding = j, now, False, False
        if j.reset >= 0:
            drop_context(a)
            a.shared = j.reset
        a.pending = j.prompt + (1 if synth and a.ji > 0 else 0)
        if j.first and snapshot:
            if snap[0] and a.pending > SYS_PREFIX:
                a.pending -= SYS_PREFIX
                a.shared = SYS_PREFIX
                st["prefix_reused"] += 1
            else:
                st["prefix_evals"] += 1
        a.gen_left = j.gen
        a.own_end = a.own + a.pending + j.gen
        a.q_wait = 0.0
        st["jobs"] += 1
        if a.seated:                            # it kept its seat through the tool wait
            st["kept_returns"] += 1
            fl["hold_s"] += now - a.hold_since
            return
        a.q_since = now
        a.parked, a.incoming = False, 0
        fresh.append(a)
        if a.st == 2 and seats and len(res_lru) < n_bufs:       # generate(): prefetch into a free buffer only
            make_resident(a, False)

    def tool_start(a, now):
        j = a.job
        a.job, a.decoding = None, False
        a.ji += 1
        if a.ji >= len(a.jobs):
            a.end = now
            if a.seated:
                seated.remove(a)
                a.seated = False
            if not synth:                       # the synthetic test keeps its contexts to the end: the state leaves lazily
                drop_context(a)
            st["done"] += 1
            return
        a.tool_t0, a.tool_end, a.calls = now, now + j.tool, j.calls
        for c in j.calls:
            a.ewma = c[1] if a.ewma is None else 0.7 * a.ewma + 0.3 * c[1]
        heapq.heappush(arrivals, (a.tool_end + 1e-9, a.id, a))
        if hold:
            a.hold_since = now                  # stays in `seated` without a job
            return
        seated.remove(a)
        a.seated = False
        if policy == "b":
            evict_state(a)
        elif policy == "today_idle" and st["parked_now"] > 0 and len(res_lru) >= n_bufs:
            evict_state(a)
            st["idle_state_evictions"] += 1

    def kv_fits(extra):
        if pool_cap == INF:
            return True
        return sum(x.own_end if x.job else x.own for x in seated) + extra.own_end <= pool_cap

    def seat(a, now):
        w = now - a.q_since
        a.q_wait += w
        if a.parked:
            park_waits.append(now - a.park_since)
        a.parked, a.incoming, a.seated, a.run_tokens = False, 0, True, 0
        seated.append(a)

    def park_fresh(now):
        for a in sorted(fresh, key=lambda x: x.id):
            a.parked, a.park_since = True, now
            st["parks"] += 1
            queue.append(a)
        del fresh[:]

    def release_holder(v, now, evict):
        seated.remove(v)
        v.seated = False
        fl["hold_s"] += now - v.hold_since
        st["holder_releases"] += 1
        if v.tool_end - now < 0.1:
            st["releases_regretted"] += 1       # its tool call ended within 100 ms of the release
        if evict:
            evict_state(v)

    def rotate(now):
        inc = incoming[0]
        if inc is not None:
            running = any(x.job for x in seated)
            if not running or inc.incoming == 2:
                seat(inc, now)
            elif inc.own + inc.shared == 0 or inc.st != 2 or make_resident(inc, False):
                inc.incoming = 2
            elif now - inc.incoming_since > incoming_timeout:
                st["seats_blocking"] += 1
                seat(inc, now)
            if not inc.seated:
                park_fresh(now)
                st["parked_now"] = len(queue)
                return
            queue.popleft()
            incoming[0] = None
        fresh.sort(key=lambda x: (x.t_submit, x.id))

        def head():
            return queue[0] if queue else (fresh[0] if fresh else None)

        def take(h):
            if queue and queue[0] is h:
                queue.popleft()
            else:
                fresh.remove(h)

        h = head()
        while h is not None and len(seated) < n_seats and kv_fits(h):
            take(h)
            seat(h, now)
            h = head()
        if h is not None and len(seated) < n_seats and not any(x.job for x in seated):
            take(h)                             # alone and too large for the pool: it runs anyway (the engine reports it)
            seat(h, now)
            st["kv_too_large"] += 1
            h = head()
        # tool-wait policies: seat holders that are not runnable give way first
        if h is not None and hold:
            waited = now - h.park_since if h.parked else 0.0
            holders = [x for x in seated if x.job is None]
            if policy == "a":
                cand = sorted(holders, key=lambda x: x.hold_since) if waited >= max_wait else []
            else:
                cand = sorted(((P.remaining(x, now), x.id, x) for x in holders), reverse=True)
                cand = [x for r, _, x in cand if r > thr]
            for v in cand:
                if h is None:
                    break
                release_holder(v, now, policy != "d")
                if kv_fits(h):
                    take(h)
                    seat(h, now)
                    h = head()
        if h is not None and seats:
            waited = now - h.park_since if h.parked else 0.0
            v = next((x for x in seated if x.job and (x.run_tokens >= quantum_tok or waited >= max_wait)), None)
            if v is not None and len(seated) - 1 < n_seats:
                seated.remove(v)
                v.seated, v.parked, v.park_since, v.q_since = False, True, now, now
                st["parks"] += 1
                st["rotations"] += 1
                if waited >= max_wait and v.run_tokens < quantum_tok:
                    st["forced_rotations"] += 1
                evict_state(v)
                st["seat_state_evictions"] += 1
                if not any(x.job for x in seated) and len(seated) < n_seats:
                    take(h)
                    seat(h, now)
                else:
                    if not h.parked:
                        fresh.remove(h)
                        h.parked, h.park_since = True, now
                        st["parks"] += 1
                        queue.appendleft(h)
                    h.incoming, h.incoming_since = 1, now
                    incoming[0] = h
                queue.append(v)                 # back of the queue (new park_since)
        park_fresh(now)
        st["parked_now"] = len(queue)

    # ---- main loop ---------------------------------------------------------------------------------------------
    now, tick = 0.0, 0
    while True:
        while arrivals and arrivals[0][0] <= now:
            _, _, a = heapq.heappop(arrivals)
            submit(a, now if a.ji == 0 else max(a.tool_end, a.t_submit))
        rotate(now)
        dec = [a for a in seated if a.job and a.decoding]
        pre = [a for a in seated if a.job and not a.decoding and a.pending > 0]
        n_wait = len(queue) + len(fresh)
        n_hold = sum(1 for a in seated if a.job is None)
        if not dec and not pre:
            cand = []
            if arrivals:
                cand.append(arrivals[0][0])
            if queue and seats:
                cand.append(queue[0].park_since + max_wait + 1e-6)
                if incoming[0] is not None:
                    cand.append(incoming[0].incoming_since + incoming_timeout + 1e-6)
            cand = [t for t in cand if t > now]
            if not cand:
                if n_wait or snap_wait:
                    raise RuntimeError("stalled with jobs left")
                break
            t2 = min(cand)
            fl["seat_idle_s"] += (t2 - now) * min(n_hold, n_wait)
            fl["idle_s"] += t2 - now
            now = t2
            continue
        parts = {}
        n_pre = 0
        if pre:
            pre.sort(key=lambda a: (a.last_served, a.id))
            budget = min(N_BATCH - len(dec), 256 if dec else N_BATCH)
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
        stepping = dec + [a for a in pre if a.id in parts]
        for a in stepping:
            make_resident(a)
            kv_touch(a, parts.get(a.id, 1) if not a.decoding else 1)
        nd = len(dec)
        fwd = A_ + B_ * min(nd, 32) + B_HI * max(0, nd - 32) + C_ * n_pre
        with_logits = nd + sum(1 for a in pre if parts.get(a.id, 0) == a.pending)
        dur = (fwd + xfer[0] + POST + POST_ROW * with_logits) / 1e3
        fl["xfer_s"] += xfer[0] / 1e3
        xfer[0] = 0.0
        fl["busy_s"] += dur
        fl["seat_idle_s"] += dur * min(n_hold, n_wait)
        fl["seat_empty_s"] += dur * min(max(0, n_seats - len(seated)), n_wait) if seats else 0.0
        fl["rows_time"] += dur * len(stepping)
        fl["dec_time"] += dur * nd
        dec_hist[nd] += 1
        tick += 1
        if tick % 64 == 0:
            ctx_samples.append(sum(x.own + x.shared for x in ags if x.end is None and x.own) / max(1, sum(1 for x in ags if x.end is None and x.own)))
        now += dur
        st["steps"] += 1
        st["dec_rows"] += nd
        st["pre_rows"] += n_pre
        for a in stepping:
            a.last_served = tick
            if a.decoding:
                got = True
            else:
                a.pending -= parts[a.id]
                got = a.pending == 0
                if got and a.job.first and not snap[0]:
                    snap[0] = True
                    for w in snap_wait:
                        heapq.heappush(arrivals, (now, w.id, w))
                    del snap_wait[:]
            if not got:
                continue
            if a.gen_left <= 0:                 # prefill only (rebuild)
                seat_waits.append(a.q_wait)
                tool_start(a, now)
                continue
            if not a.got_first:
                a.got_first = True
                ttfts.append(now - a.t_submit)
            a.gen_left -= 1
            a.run_tokens += 1
            st["generated"] += 1
            if a.gen_left == 0:
                seat_waits.append(a.q_wait)
                tool_start(a, now)
            else:
                a.decoding = True
    wall = now
    n = max(1, st["steps"])
    comp = [a.end - a.start for a in ags]
    hist = sorted(dec_hist.elements())
    swaps = st["state_out"] + st["state_in"]
    r = dict(label=label, agents=len(ags), seats=seats, policy=policy, thr=thr if policy in ("c", "d") else "", pred=pred if policy in ("c", "d") else "",
             hi=hi, kv_scale=kv_scale, pool_gib=round(pool_cap * kv_bytes_pos / kv_scale / GIB, 2) if pool_pos else "",
             wall_s=wall, busy_share=fl["busy_s"] / wall, steps=st["steps"], step_ms=fl["busy_s"] * 1e3 / n,
             gen_tok_s=st["generated"] / wall, prompt_tok_s=st["pre_rows"] / wall, generated=st["generated"], prompt_rows=st["pre_rows"],
             dec_mean=st["dec_rows"] / n, dec_p10=pct(hist, 0.1), dec_p50=pct(hist, 0.5), dec_p90=pct(hist, 0.9), dec_max=hist[-1] if hist else 0,
             dec_time_weighted=fl["dec_time"] / max(1e-9, fl["busy_s"]), rows_time_weighted=fl["rows_time"] / max(1e-9, fl["busy_s"]), pre_mean=st["pre_rows"] / n,
             state_out=st["state_out"], state_in=st["state_in"], state_gib=swaps * STATE_MIB / 1024.0, swaps_per_ktok=1e3 * swaps / max(1, st["generated"]),
             kv_gib=fl["kv_out_gib"] + fl["kv_in_gib"], kv_out_gib=fl["kv_out_gib"], kv_in_gib=fl["kv_in_gib"], kv_restores=st["kv_restores"], xfer_s=fl["xfer_s"],
             kv_overcommit_steps=st["kv_overcommit_steps"], mean_ctx=sum(ctx_samples) / max(1, len(ctx_samples)),
             parks=st["parks"], rotations=st["rotations"], forced_rotations=st["forced_rotations"], seats_blocking=st["seats_blocking"],
             holder_releases=st["holder_releases"], releases_regretted=st["releases_regretted"], kept_returns=st["kept_returns"],
             seat_idle_s=fl["seat_idle_s"], seat_idle_pct=100.0 * fl["seat_idle_s"] / (wall * seats) if seats else 0.0, seat_empty_s=fl["seat_empty_s"],
             seat_wait_p50=pct(seat_waits, 0.5), seat_wait_p95=pct(seat_waits, 0.95), seat_wait_max=max(seat_waits, default=0.0),
             park_wait_max=max(park_waits, default=0.0), park_wait_total=sum(park_waits),
             ttft_p50=pct(ttfts, 0.5), ttft_p95=pct(ttfts, 0.95), ttft_max=max(ttfts, default=0.0),
             completion_p50=pct(comp, 0.5), completion_p95=pct(comp, 0.95), completion_max=max(comp))
    r["_hist"] = dec_hist
    return r


def rnd(r):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("_")}


def write_csv(path, rows):
    rows = [rnd(r) for r in rows]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ==== 2a. validation ===============================================================================================
def cmd_validate(out):
    os.makedirs(out, exist_ok=True)
    rows = []

    def add(run, metric, measured, simulated, note=""):
        rows.append(dict(run=run, metric=metric, measured=measured, simulated=round(simulated, 2), error_pct=round(100.0 * (simulated - measured) / measured, 1) if measured else "", note=note))

    work, prior, tr = trace_jobs(27)
    ref = tr["reference"]
    idle_after = ref["uptime_s"] - ref["busy_s"]                  # measured GPU idle (verifier, teardown, start): not simulated
    for c in (1.5, 1.7, 1.9):
        m = dict(REAL, C=c)
        s = simulate(work, seats=0, bufs=48, model=m, prior=prior)
        run = f"real27_c{c}"
        add(run, "gpu_busy_s", ref["busy_s"], s["wall_s"] * s["busy_share"])
        add(run, "steps", ref["steps"], s["steps"])
        add(run, "step_ms", 1e3 * ref["busy_s"] / ref["steps"], s["step_ms"])
        add(run, "rows_per_step_time_weighted", ref["batch_time_s"] / ref["busy_s"], s["rows_time_weighted"], "sessions in a step, weighted by step time (the 15.6)")
        add(run, "decoding_rows_per_step", ref["decode_tokens"] / ref["decode_steps"], s["dec_mean"])
        add(run, "generated_tokens", ref["decode_tokens"], s["generated"])
        add(run, "prompt_tokens_evaluated", ref["prefill_tokens"], s["prompt_rows"])
        add(run, "tok_s_busy", ref["decode_tokens"] / ref["busy_s"], s["generated"] / (s["wall_s"] * s["busy_share"]))
        add(run, "tok_s_wall", ref["decode_tokens"] / ref["uptime_s"], s["generated"] / (s["wall_s"] + idle_after), f"simulated wall + the measured {idle_after:.0f} s without steps")
        add(run, "last_session_end_s", 3046.4 + 0.97, s["completion_max"], "the measured sessions ended at their time limits")
    # the synthetic engine-level point: 256 logical agents, 32 seats (figures of the milestone run as given in the task;
    # tok/s and steps from results/native_cuda/vcm3_engine_run2)
    for pol in ("today", "today_idle"):
        s = simulate(synth_jobs(256), seats=32, policy=pol, model=SYN, snapshot=False, synth=True)
        run = f"synthetic256_seats32_{pol}"
        add(run, "tok_s", 158.78, s["gen_tok_s"], "the measured run has an unexplained 13.7 ms per step (sched_sim README)")
        add(run, "steps", 1773, s["steps"])
        add(run, "decoding_rows_per_step", 28.4, s["dec_mean"])
        add(run, "state_evictions", 1341, s["state_out"])
        add(run, "state_reloads", 1126, s["state_in"])
        add(run, "rotations", 112, s["rotations"])
        add(run, "parks", 1102, s["parks"])
        add(run, "park_wait_max_s", 135.0, s["park_wait_max"])
        add(run, "seats_blocking", 18, s["seats_blocking"], "steps in which the incoming context waited 2 s for a free buffer")
    with open(os.path.join(out, "validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cur = None
    for r in rows:
        if r["run"] != cur:
            cur = r["run"]
            print(f"\n== {cur} (SIMULATED vs measured)")
        print(f"  {r['metric']:30s} measured {r['measured']:>11.2f}  SIMULATED {r['simulated']:>11.2f}  {r['error_pct']:>6} %  {r['note']}")


# ==== 2b / 3. grids ================================================================================================
COLS = [("gen_tok_s", "tok/s", 6, 1), ("prompt_tok_s", "ptok/s", 6, 0), ("busy_share", "busy", 5, 3), ("dec_mean", "dec", 5, 1), ("dec_p10", "p10", 4, 0), ("dec_p50", "p50", 4, 0),
        ("dec_p90", "p90", 4, 0), ("dec_max", "max", 4, 0), ("state_gib", "stGiB", 6, 0), ("kv_gib", "kvGiB", 6, 0), ("swaps_per_ktok", "sw/kt", 6, 2), ("seat_idle_pct", "idle%", 5, 2),
        ("seat_wait_p50", "sw50", 6, 1), ("seat_wait_p95", "sw95", 6, 0), ("seat_wait_max", "swmax", 6, 0), ("ttft_p50", "tt50", 6, 1), ("ttft_p95", "tt95", 6, 0), ("ttft_max", "ttmax", 6, 0),
        ("completion_p50", "done50", 7, 0), ("completion_p95", "done95", 7, 0)]


def show(rows, keys):
    print("SIMULATED  " + " ".join(f"{k:>10s}" for k in keys) + " " + " ".join(f"{h:>{w}s}" for _, h, w, _ in COLS))
    for r in rows:
        print("           " + " ".join(f"{str(r[k]):>10s}" for k in keys) + " " + " ".join(f"{r[c]:>{w}.{p}f}" for c, _, w, p in COLS))
    sys.stdout.flush()


def cmd_grid(out, agents_list, seats_list):
    os.makedirs(out, exist_ok=True)
    rows, hist = [], []
    for N in agents_list:
        work, prior, _ = trace_jobs(N)
        for hi in ("lin", "pess"):
            for n in seats_list:
                if hi == "pess" and n <= 32:
                    continue                    # identical to 'lin': a step never has more than `seats` decoding rows
                r = simulate(work, seats=n, policy="today", prior=prior, hi=hi, pool_pos=positions(pool_gib(n, 1)), label="trace")
                rows.append(r)
                for k, c in sorted(r["_hist"].items()):
                    hist.append(dict(agents=N, seats=n, hi=hi, kv_scale=1.0, decoding_rows=k, steps=c))
                show([r], ["agents", "seats", "hi", "kv_scale"])
        # KV what-if: the same sessions with a KV footprint 2x / 3.3x per position (mean context ~ 24k / ~40k tokens);
        # compute per token unchanged, so this isolates the cost of moving pages
        for sc in (2.0, 3.3):
            for n in (32, 48):
                if n not in seats_list:
                    continue
                r = simulate(work, seats=n, policy="today", prior=prior, pool_pos=positions(pool_gib(n, 1)) / sc, kv_scale=sc, label="trace_kv_what_if")
                rows.append(r)
                show([r], ["agents", "seats", "hi", "kv_scale"])
    write_csv(os.path.join(out, "grid.csv"), rows)
    with open(os.path.join(out, "rows_hist.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)


def cmd_test(out):
    """Predictions for the proposed GPU runs: trace_replay --max-sessions 16 --replicate R --time-limit 1200."""
    os.makedirs(out, exist_ok=True)
    rows = []
    for N, seat_list in ((64, (32, 48, 64)), (128, (32, 48)), (256, (32, 48))):
        work, prior, _ = trace_jobs(N, base=16)
        for n in seat_list:
            for hi in ("lin", "pess"):
                if hi == "pess" and n <= 32:
                    continue
                for pol in ("today", "today_idle"):
                    r = simulate(work, seats=n, policy=pol, prior=prior, hi=hi, pool_pos=positions(pool_gib(n, 1)), time_limit=1200.0, label="replay_1200s")
                    rows.append(r)
                    show([r], ["agents", "seats", "hi", "policy"])
                    print(f"             wall {r['wall_s']:.0f} s, rotations {r['rotations']}, seats_blocking {r['seats_blocking']}, seat-empty {r['seat_empty_s']:.0f} seat-s, park wait max {r['park_wait_max']:.0f} s, step {r['step_ms']:.0f} ms")
    write_csv(os.path.join(out, "gpu_test_predictions.csv"), rows)


POLICY_SET = [("today", "", ""), ("today_idle", "", ""), ("a", "", ""), ("b", "", "")] + \
             [("c", t, "class") for t in (0.0066, 0.1, 1.0, 5.0)] + [("d", t, "class") for t in (0.0066, 0.1, 1.0, 5.0)] + \
             [("d", 1.0, "ewma"), ("d", 1.0, "oracle"), ("d", 5.0, "oracle")]


def cmd_policy(out, cells):
    os.makedirs(out, exist_ok=True)
    rows = []
    for N, n in cells:
        work, prior, _ = trace_jobs(N)
        for pol, thr, pred in POLICY_SET:
            r = simulate(work, seats=n, policy=pol, thr=thr or 1.0, pred=pred or "class", prior=prior, pool_pos=positions(pool_gib(n, 1)), label="trace")
            rows.append(r)
            show([r], ["agents", "seats", "policy", "thr", "pred"])
    # diagnostic, not a tool-wait policy: the incoming context does not wait 2 s for a free state buffer
    for N, n in cells:
        work, prior, _ = trace_jobs(N)
        for pol in ("today", "d"):
            r = simulate(work, seats=n, policy=pol, thr=0.1, prior=prior, pool_pos=positions(pool_gib(n, 1)), incoming_timeout=0.0, label="trace_no_2s_wait")
            rows.append(r)
            show([r], ["agents", "seats", "policy", "thr", "label"])
    write_csv(os.path.join(out, "policy.csv"), rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "classes", "validate", "grid", "policy", "test", "one"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--agents", type=int, nargs="*", default=[64, 128, 256])
    ap.add_argument("--seats", type=int, nargs="*", default=[16, 24, 32, 48, 64])
    ap.add_argument("--cells", default="64:32,64:48,128:32,128:48,256:32,256:48", help="policy: agents:seats,...")
    ap.add_argument("--policy", default="today", choices=["today", "today_idle", "a", "b", "c", "d"])
    ap.add_argument("--thr", type=float, default=1.0)
    ap.add_argument("--pred", default="class", choices=["class", "ewma", "oracle"])
    ap.add_argument("--hi", default="lin", choices=list(HI))
    ap.add_argument("--kv-scale", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan(a.out)
    elif a.cmd == "classes":
        cmd_classes(a.out)
    elif a.cmd == "validate":
        cmd_validate(a.out)
    elif a.cmd == "grid":
        cmd_grid(a.out, a.agents, a.seats)
    elif a.cmd == "test":
        cmd_test(a.out)
    elif a.cmd == "policy":
        cmd_policy(a.out, [tuple(int(x) for x in c.split(":")) for c in a.cells.split(",")])
    else:
        work, prior, _ = trace_jobs(a.agents[0])
        n = a.seats[0]
        r = simulate(work, seats=n, policy=a.policy, thr=a.thr, pred=a.pred, prior=prior, hi=a.hi, pool_pos=positions(pool_gib(n, 1)) / a.kv_scale, kv_scale=a.kv_scale)
        print("SIMULATED " + json.dumps(rnd(r)))


if __name__ == "__main__":
    main()
