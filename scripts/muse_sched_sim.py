#!/usr/bin/env python3
"""Trace-driven simulation of the HOUSHO scheduler for Muse Glimmer (EVERY NUMBER IT PRINTS IS SIMULATED).

A model without a recurrent state: a sequence owns K/V pages only. Three quantities are separate here, as in
docs/muse-scheduler.md: logical agents (--agents), contexts resident on the GPU (two page pools) and the rows of a
step (the policy). Nothing here touches the engine, the GPU or the scheduler source.

  scripts/muse_sched_sim.py validate                      the cost model against the synthetic grid, the sustained
                                                          run and the two measured trace replays (errors printed)
  scripts/muse_sched_sim.py one --agents 256 --policy cont [--cap 8192] [--thermal 1.35] [--gen-scale 2] ...
  scripts/muse_sched_sim.py sweep --out results/muse-sched/sim [--jobs 12] [--set main,adm,ctx,scale,resid]
  scripts/muse_sched_sim.py policies                      list the policies

Workload: the sessions of tests/data/traces/load_default_p32.trace.json (27 sessions of the OLD model's real agents:
prompt rows, generated tokens and tool time per turn), replicated like tests/trace_replay.cpp (copy r starts r * 7 s
later). Muse's own turn shapes are not measured yet: --gen-scale and --prompt-scale multiply the tokens of every turn.
Compaction: 'trace' replays the logged rebuilds (validation); 'cap' rebuilds when the context would pass --cap.

What is modelled as in src/scheduler/scheduler.cpp (policy 'cont' = the default behaviour):
  * one pass per step: one row per decoding context, then prompt rows: min(n_batch - D, prefill_chunk while anybody
    decodes, else n_batch), equal shares in (last_served, id) order, then the remainder in that order
  * the pass that evaluates the last prompt row yields the first token; a turn of g tokens takes g - 1 decoding rows
    and leaves its last token to be evaluated with the next prompt
  * the system prefix is shared once a snapshot of it exists (the first context that passed it), rebuilds reuse it
  * the policies of HOUSHO_PREFILL_POLICY (decode_first, prefill_first, split) as the C++ decides them
Step time: scripts/muse_step_cost.json (measured tables; what is assumed is listed there).
Not modelled: sequence ids and their limit, snapshot eviction, the snapshot boundary inside a chunk, host time of the
scheduler (measured: 0.1 % of the wall), transfer stalls (transfers are assumed to overlap the steps).
"""
import argparse, bisect, heapq, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRACE = os.path.join(HERE, "..", "tests", "data", "traces", "load_default_p32.trace.json")
COST = os.path.join(HERE, "muse_step_cost.json")
INF = float("inf")
ROW_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, 32, "17-32"), (33, 64, "33-64"), (65, 128, "65-128"), (129, 1 << 30, "129+")]


class Cost:
    def __init__(self, path=COST, thermal=1.0):
        j = json.load(open(path))
        self.j = j
        self.rows = j["rows"]
        self.lin, self.loc, self.oth, self.cg = j["linears_ms"], j["attn_local_ms"], j["other_ms"], j["c_global_ms_per_row_kpos"]
        self.window = j["local_window"]
        fb = j["global_fallback"]
        self.fb_pos, self.fb_factor = fb["sum_positions"], fb["factor"]
        self.post = j["post_ms"]
        self.thermal = thermal

    def tab(self, t, r):
        x = self.rows
        if r <= x[0]:
            return t[0]
        if r >= x[-1]:
            return t[-1] * r / x[-1]
        i = bisect.bisect_right(x, r)
        f = (r - x[i - 1]) / (x[i] - x[i - 1])
        return t[i - 1] + f * (t[i] - t[i - 1])

    def step_ms(self, rows, sum_pos, sum_fill, n_prompt, dec_pos=0):
        """rows of the pass; sum_pos: sum over rows of the positions the row attends to; sum_fill: sum over rows of
        min(position, window) / window; n_prompt: prompt rows among them; dec_pos: positions of the decoding rows."""
        if rows <= 0:
            return 0.0
        g = self.tab(self.cg, rows) * sum_pos / 1000.0
        if n_prompt == 0 and dec_pos > self.fb_pos:
            g *= self.fb_factor
        return self.thermal * (self.tab(self.lin, rows) + self.tab(self.oth, rows) + self.tab(self.loc, rows) * sum_fill / rows + g) + self.post


# ---- policies --------------------------------------------------------------------------------------------------
# n_batch     most rows of a pass                    chunk       prompt rows of a pass while contexts decode
# cap         most decoding rows of a pass, least recently served first (HOUSHO_DECODE_BATCH); 0: all
# width       jobs admitted at once, first come first served, each runs to its end (SchedConfig::max_active); 0: all
# budget_ms   cost-weighted budget of a pass: rows are taken in order while the predicted time stays under it
#             (HOUSHO_STEP_BUDGET_MS); a long-context row costs more of it
# aging       True: decoding rows and prompts in ONE order, longest since last service first (HOUSHO_SCHED_AGING)
# max_wait_s  a job not served for this long goes into the next pass whatever the cap or budget (HOUSHO_SCHED_MAX_WAIT_S)
#             (service gap in the output: from the end of the pass that last carried a job, or its submission, to the
#             end of the next pass that carries it)
# order       prompts: 'share' equal shares (default) | 'fifo' oldest first, whole room | 'srpt' shortest first
# mix         None | ('decode_first', rows) | ('prefill_first', min_rows, max_run) | ('split', min_rows, decode_steps, wait_ms)
BASE = dict(n_batch=1024, chunk=1024, cap=0, width=0, budget_ms=0.0, aging=False, max_wait_s=0.0, order="share", mix=None, prefill_min=32)
POLICIES = {"cont": {}}                                                    # continuous batching: today's behaviour
for _b in (8, 16, 32, 64, 128):
    POLICIES["fixed%d" % _b] = dict(width=_b)                              # (a) fixed batch, FIFO admission
    POLICIES["cap%d" % _b] = dict(cap=_b, max_wait_s=10.0)                 # (a') physical cap with fair rotation
for _t in (100, 150, 250, 400):
    POLICIES["budget%d" % _t] = dict(budget_ms=float(_t), max_wait_s=10.0)  # (c) token budget by cost
    POLICIES["aging%d" % _t] = dict(budget_ms=float(_t), aging=True, max_wait_s=10.0)   # (f) one order by waiting time
for _c in (256, 512, 2048):
    POLICIES["chunk%d" % _c] = dict(chunk=_c, n_batch=max(1024, _c))       # (d) chunked prefill mixed with decode
POLICIES["chunk1024"] = {}
POLICIES["split"] = dict(mix=("split", 256, 4, 500))                       # (d) prefill-only passes
POLICIES["split_1"] = dict(mix=("split", 256, 1, 500))
POLICIES["decode_first"] = dict(mix=("decode_first", 128))                 # (e)
POLICIES["prefill_first"] = dict(mix=("prefill_first", 512, 2))            # (e)
POLICIES["fifo"] = dict(order="fifo")
POLICIES["srpt"] = dict(order="srpt")
POLICIES["cap64_chunk256"] = dict(cap=64, chunk=256, max_wait_s=10.0)
POLICIES["budget250_fifo"] = dict(budget_ms=250.0, order="fifo", max_wait_s=10.0)
POLICIES["budget250_srpt"] = dict(budget_ms=250.0, order="srpt", max_wait_s=10.0)   # = HOUSHO_STEP_BUDGET_MS=250 with prefill_policy 1
POLICIES["budget400_srpt"] = dict(budget_ms=400.0, order="srpt", max_wait_s=10.0)
POLICIES["cap64_srpt"] = dict(cap=64, order="srpt", max_wait_s=10.0)
for _w in (128, 256):                                                      # admission width + prompt order (+ budget): many logical agents
    POLICIES["fixed%d_srpt" % _w] = dict(width=_w, order="srpt")
    POLICIES["fixed%d_budget400_srpt" % _w] = dict(width=_w, order="srpt", budget_ms=400.0, max_wait_s=10.0)
POLICIES["fixed256"] = dict(width=256)
POLICIES["cap128_srpt"] = dict(cap=128, order="srpt", max_wait_s=10.0)

# ---- residency (K/V pages only) ----------------------------------------------------------------------------------
# host        True: evicted pages go to host memory and come back (bytes / transfer rate); False: they are dropped and
#             the context is evaluated again when it returns
# tau_s       hysteresis: an idle context (waiting for its tool) may be evicted only after it has been idle this long
# quantum     generated tokens after which a RUNNING context may be evicted for one that waits for memory (0: never)
# wait_s      a job that has waited this long for memory may push out the longest-resident running context regardless
# min_res_s   ... but only one that has been resident this long and has been in a pass since it came (hysteresis for
#             running contexts: nobody is swapped out before it ran, and the swap rate is at most residents / min_res_s)
RESID = {
    "lazy":      dict(host=True, tau_s=0.0, quantum=0, wait_s=INF, min_res_s=0.0),     # idle contexts leave when a pass needs their pages (longest idle first)
    "tau2":      dict(host=True, tau_s=2.0, quantum=0, wait_s=INF, min_res_s=0.0),
    "tau2_rot":  dict(host=True, tau_s=2.0, quantum=256, wait_s=30.0, min_res_s=10.0),  # recommended: hysteresis + rotation of running contexts
    "rot":       dict(host=True, tau_s=0.0, quantum=256, wait_s=30.0, min_res_s=10.0),
    "rot60":     dict(host=True, tau_s=2.0, quantum=256, wait_s=60.0, min_res_s=30.0),
    "thrash":    dict(host=True, tau_s=0.0, quantum=1, wait_s=0.0, min_res_s=0.0),      # negative control: swap whenever anybody waits
    "drop":      dict(host=False, tau_s=0.0, quantum=0, wait_s=INF, min_res_s=0.0),     # no host tier: evicted contexts are evaluated again
}


class Agent:
    __slots__ = ("id", "turns", "k", "ctx", "shared", "pend", "gen", "done_gen", "decoding", "job", "rebuild", "carry", "t_submit", "t_first",
                 "t_touch", "last_served", "admitted", "scheduled", "where", "ready_at", "gp", "lp", "idle_since", "run_tokens", "run_since",
                 "lost", "t_start", "t_end", "turns_done", "gen_total", "job_time", "max_gap", "t_ttft", "evicted_at", "mem_since", "fin")

    def __init__(self, i, turns, t_start):
        self.id, self.turns, self.k, self.t_start = i, turns, 0, t_start
        self.ctx = self.shared = self.pend = self.gen = self.done_gen = self.carry = 0
        self.decoding = self.job = self.rebuild = self.admitted = self.scheduled = False
        self.t_submit = self.t_first = self.t_touch = self.ready_at = self.idle_since = self.run_since = 0.0
        self.last_served = 0
        self.where = "gpu"
        self.gp = self.lp = 0
        self.run_tokens = self.lost = self.turns_done = self.gen_total = 0
        self.job_time = self.max_gap = self.t_ttft = 0.0
        self.t_end = -1.0
        self.evicted_at = -INF
        self.mem_since = -1.0
        self.fin = False


def pct(v, q):
    if not v:
        return 0.0
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))]


def load_sessions(path=TRACE):
    t = json.load(open(path))
    return t.get("system_prefix", 2152), t["sessions"]


def simulate(agents=54, policy="cont", resid="lazy", cap=0, compaction=None, time_limit=840.0, max_turns=0, gen_scale=1.0, prompt_scale=1.0,
             tool_scale=1.0, stagger=7.0, thermal=1.0, cost_path=COST, trace_path=TRACE, overrides=None, pool_gib=None, host_gib=None,
             rebuild_rows=0, ref_ctx=0, clock_mhz=None):
    """clock_mhz: one-a-minute clock readings of a measured run (validation only): the thermal factor then follows
    1410 / clock, the clock interpolated between the readings and 1,410 MHz at the start."""
    P = dict(BASE)
    P.update(POLICIES[policy])
    if overrides:
        P.update(overrides)
    Rz = dict(RESID[resid])
    C = Cost(cost_path, thermal)
    kv = C.j["kv"]
    prefix, base = load_sessions(trace_path)
    compaction = compaction or ("cap" if cap else "trace")
    page = kv["page_positions"]
    win_pages = (C.window - 1 + page - 1) // page + 1                       # local pages a sequence holds between steps
    g_page_b, l_page_b = kv["global_bytes_per_pos"] * page, kv["local_bytes_per_pos"] * page
    pool_b = (pool_gib if pool_gib is not None else kv["pool_gib"]) * 2 ** 30
    ref = ref_ctx or cap or 8192                                            # the split maximises sequences of this length (muse_model.cu)
    n_ref = pool_b / (math.ceil(ref / page) * g_page_b + win_pages * l_page_b)
    cap_l = int(n_ref * win_pages) + 64
    cap_g = int((pool_b - cap_l * l_page_b) / g_page_b)
    host_b = (host_gib if host_gib is not None else kv["host_gib"]) * 2 ** 30 if Rz["host"] else 0
    rate_b = kv["transfer_gib_s"] * 2 ** 30
    mean_rebuild = 5175                                                     # mean rows a logged rebuild evaluated beside the prefix

    ags = []
    n_base = len(base)
    for i in range(agents):
        s, r = base[i % n_base], i // n_base
        turns = s["turns"][:max_turns] if max_turns else s["turns"]
        ags.append(Agent(i, turns, s.get("start_s", 0.0) + r * stagger))

    st = dict(steps=0, busy=0.0, gen=0, prompt=0, cached=0, rebuild_rows=0, lost_rows=0, dec_time=0.0, pure=0, mixed=0, ponly=0, evictions=0, restores=0,
              drops=0, xfer_bytes=0.0, pingpong=0, mem_waits=0, rot_out=0, overflow=0, compactions=0, forced=0)
    hist_t = [0.0] * len(ROW_BUCKETS)
    hist_n = [0] * len(ROW_BUCKETS)
    queue_w, ttfts, tpots, gaps, mem_w = [], [], [], [], []
    used = [0, 0]                                                           # pages in use: global, local
    peak = [0, 0]
    area = [0.0, 0.0]
    host_used = [0.0]
    host_peak = [0.0]
    snap = [False]
    jobs = {}                                                               # agents with a job
    events = []                                                             # (time, id): a session starts its next turn
    for a in ags:
        heapq.heappush(events, (a.t_start, a.id))
    now = 0.0
    tick = 0
    since_prefill, ponly_run = 1 << 20, 0

    def pages_of(a, extra=0):
        priv = max(0, a.ctx + extra - a.shared)
        gp = (priv + page - 1) // page
        return gp, min(gp, win_pages)

    def charge(a, extra=0):
        gp, lp = pages_of(a, extra)
        used[0] += gp - a.gp
        used[1] += lp - a.lp
        a.gp, a.lp = gp, lp
        if used[0] > peak[0]: peak[0] = used[0]
        if used[1] > peak[1]: peak[1] = used[1]

    def bytes_of(a):
        return a.gp * g_page_b + a.lp * l_page_b

    def evict(a, t):                                                        # pages leave the GPU
        b = bytes_of(a)
        used[0] -= a.gp
        used[1] -= a.lp
        st["evictions"] += 1
        a.evicted_at = t
        if host_b > 0:
            while host_used[0] + b > host_b:                                # host memory is full: the longest-evicted context is dropped
                v = min((x for x in ags if x.where == "host" and not x.job), key=lambda x: x.evicted_at, default=None)
                if v is None:
                    break
                host_used[0] -= v.gp * g_page_b + v.lp * l_page_b
                v.where, v.lost, v.gp, v.lp = "none", v.ctx, 0, 0
                v.ctx = v.shared = 0
                st["drops"] += 1
            a.where = "host"
            host_used[0] += b
            host_peak[0] = max(host_peak[0], host_used[0])
            st["xfer_bytes"] += b
        else:
            a.where, a.lost, a.gp, a.lp = "none", a.ctx, 0, 0
            a.ctx = a.shared = 0
            st["drops"] += 1

    def make_room(need_g, need_l, t, waited, keep):
        """Free pages for (need_g, need_l). Idle contexts first (idle at least tau, longest idle first); then, if the
        policy rotates, running contexts that had their quantum (or any, once the waiter has waited wait_s)."""
        def short():
            return used[0] + need_g > cap_g or used[1] + need_l > cap_l
        if not short():
            return True
        if need_g >= fail_g[0] and waited < Rz["wait_s"]:
            return False
        if need_g >= fail_w[0] and (keep is None or keep.mem_since >= fail_w[1]):
            return False                                                    # a waiter ahead of this one already found nobody to push out in this step
        # idle: no job, or a job that admission holds outside the passes (the engine evicts any sequence that is not in a pass)
        idle = sorted((x for x in ags if x.where == "gpu" and (not x.job or not x.admitted) and x.gp > 0 and x is not keep and t - x.idle_since >= Rz["tau_s"]),
                      key=lambda x: (x.idle_since, x.id))
        for v in idle:
            evict(v, t)
            if not short():
                return True
        # then contexts whose job itself waits for memory behind this one (they are in no pass: the engine may take their pages)
        mine = keep.mem_since if keep is not None and keep.mem_since >= 0 else t
        for v in sorted((x for x in jobs.values() if x.where == "gpu" and x is not keep and x.gp > 0 and x.mem_since > mine), key=lambda x: (-x.mem_since, x.id)):
            evict(v, t)
            if not short():
                return True
        if Rz["quantum"] > 0 or waited >= Rz["wait_s"]:
            run = sorted((x for x in jobs.values() if x.where == "gpu" and x is not keep and x.gp > 0 and x.ready_at <= t and x.t_touch > x.run_since and
                          ((waited >= Rz["wait_s"] and t - x.run_since >= Rz["min_res_s"]) or (Rz["quantum"] > 0 and x.run_tokens >= Rz["quantum"]))),
                         key=lambda x: (x.run_since, x.id))
            for v in run:
                evict(v, t)
                st["rot_out"] += 1
                v.mem_since = t
                if not short():
                    return True
        if short():
            fail_g[0] = min(fail_g[0], need_g)
            if waited >= Rz["wait_s"] and keep is not None and keep.mem_since >= 0 and need_g < fail_w[0]:
                fail_w[0], fail_w[1] = need_g, keep.mem_since
            return False
        return True

    def submit(a, t):
        """The session's next job: a rebuild (prompt only) or a turn."""
        if a.k >= len(a.turns) or (time_limit > 0 and t >= time_limit):
            a.fin, a.t_end = True, t
            if a.where == "gpu":
                used[0] -= a.gp
                used[1] -= a.lp
            elif a.where == "host":
                host_used[0] -= bytes_of(a)
            a.gp = a.lp = 0
            a.where = "none"
            return
        u = a.turns[a.k]
        p = max(1, int(round(u["prompt"] * prompt_scale))) if a.k > 0 else max(1, prefix + int(round((u["prompt"] - prefix) * prompt_scale)))
        g = max(1, int(round(u["gen"] * gen_scale)))
        a.job, a.t_submit, a.t_touch, a.admitted, a.scheduled, a.decoding = True, t, t, False, False, False
        a.done_gen, a.run_tokens, a.run_since, a.mem_since = 0, 0, t, -1.0
        jobs[a.id] = a
        need_rebuild = ("compact" in u) if compaction == "trace" else (cap > 0 and a.ctx + a.lost + a.carry + p + g > cap and a.ctx + a.lost > prefix)
        if need_rebuild and not a.rebuild:
            # release the context, evaluate prefix + summary again (the agent's compaction)
            if a.where == "gpu":
                used[0] -= a.gp
                used[1] -= a.lp
            elif a.where == "host":
                host_used[0] -= bytes_of(a)
            a.gp = a.lp = 0
            a.ctx = a.shared = a.carry = a.lost = 0
            a.where = "gpu"
            rb = u["compact"]["evaluated"] if compaction == "trace" else (rebuild_rows or min(mean_rebuild, max(256, cap // 4)))
            a.rebuild, a.gen = True, 0
            if snap[0]:
                a.ctx = a.shared = prefix
                st["cached"] += prefix
                a.pend = rb
            else:
                a.pend = prefix + rb
            st["compactions"] += 1
            return
        a.rebuild = False
        a.gen = g
        if a.where == "none" and a.lost > 0:                                # its pages were dropped: everything is evaluated again
            again = a.lost
            a.lost = 0
            a.where = "gpu"
            if snap[0] and again >= prefix:
                a.ctx = a.shared = prefix
                again -= prefix
            st["lost_rows"] += again
            a.pend = again + a.carry + p
        elif a.ctx == 0 and a.k == 0 and snap[0] and p > prefix:
            a.ctx = a.shared = prefix
            st["cached"] += prefix
            a.pend = p - prefix
            a.where = "gpu"
        else:
            a.pend = a.carry + p
        a.carry = 0

    def finish(a, t):
        del jobs[a.id]
        a.job = False
        a.job_time += t - a.t_submit
        a.idle_since = t
        charge(a)                                                           # the commitment of the job ends: what it really holds
        if a.rebuild:
            submit(a, t)                                                    # the turn follows the rebuild at once
            return
        a.turns_done += 1
        if a.done_gen > 1:
            tpots.append((t - a.t_ttft) * 1e3 / (a.done_gen - 1))
        tool = a.turns[a.k]["tool_s"] * tool_scale
        a.k += 1
        a.carry = 1
        heapq.heappush(events, (t + (tool if a.k < len(a.turns) else 0.0), a.id))

    commit_gen = 256
    fail_g = [1 << 60]
    fail_w = [1 << 60, 0.0]
    while True:
        while events and events[0][0] <= now:
            te, i = heapq.heappop(events)
            submit(ags[i], te)
        if not jobs:
            if not events:
                break
            now = max(now, events[0][0])
            continue
        fail_w[0] = 1 << 60
        fail_g[0] = 1 << 60                                                 # smallest request make_room() could not serve in this step
        # admission by width (first come, first served; a job runs to its end)
        if P["width"] > 0:
            running = sum(1 for a in jobs.values() if a.admitted)
            if running < P["width"]:
                for a in sorted((a for a in jobs.values() if not a.admitted), key=lambda a: (a.t_submit, a.id)):
                    if running >= P["width"]:
                        break
                    a.admitted = True
                    running += 1
        else:
            for a in jobs.values():
                a.admitted = True
        # residency: every admitted job needs its pages on the GPU and room for what it will add
        cand = []
        for a in sorted((a for a in jobs.values() if a.admitted), key=lambda a: (a.mem_since if a.mem_since >= 0 else a.t_submit, a.id)):
            if a.where == "host":
                gp, lp = a.gp, a.lp
                waited = now - (a.mem_since if a.mem_since >= 0 else a.t_submit)
                if now - a.evicted_at < Rz["tau_s"] and waited < Rz["wait_s"] and (used[0] + gp > cap_g or used[1] + lp > cap_l):
                    continue                                                # hysteresis the other way: no swap back in at once
                a.gp = a.lp = 0
                if not make_room(gp, lp, now, waited, a):
                    a.gp, a.lp = gp, lp
                    if a.mem_since < 0:
                        a.mem_since = now
                        st["mem_waits"] += 1
                    continue
                host_used[0] -= gp * g_page_b + lp * l_page_b
                a.where = "gpu"
                used[0] += gp
                used[1] += lp
                a.gp, a.lp = gp, lp
                b = bytes_of(a)
                st["xfer_bytes"] += b
                st["restores"] += 1
                if now - a.evicted_at < 5.0:
                    st["pingpong"] += 1
                a.ready_at = now + b / rate_b
                a.run_since, a.run_tokens = now, 0
            if a.where != "gpu":
                a.where = "gpu"
            # commitment: the rest of the prompt and a little generation must fit (scheduler.cpp, kv_commit_gen)
            extra = a.pend + min(commit_gen, max(0, a.gen - a.done_gen))
            gp, lp = pages_of(a, extra)
            if gp > a.gp or lp > a.lp:
                waited = now - (a.mem_since if a.mem_since >= 0 else a.t_submit)
                if not make_room(gp - a.gp, lp - a.lp, now, waited, a):
                    if a.scheduled or a.decoding:
                        st["overflow"] += 1                                 # a running job outgrew its commitment: counted, not modelled
                    else:
                        if a.mem_since < 0:
                            a.mem_since = now
                            st["mem_waits"] += 1
                        continue
                charge(a, extra)
            if a.mem_since >= 0:
                mem_w.append(now - a.mem_since)
                a.mem_since = -1.0
                a.run_since, a.run_tokens = now, 0
            cand.append(a)
        cand = [a for a in cand if a.where == "gpu" and a.ready_at <= now]  # one pushed out for a later waiter in this loop is not in the pass
        if not cand:
            nxt = min([a.ready_at for a in jobs.values() if a.ready_at > now] + ([events[0][0]] if events else []) +
                      [x.idle_since + Rz["tau_s"] for x in ags if x.where == "gpu" and not x.job and x.gp > 0 and x.idle_since + Rz["tau_s"] > now], default=None)
            if nxt is None:
                # everybody waits for memory and nobody can leave: the smallest job is failed in the C++; here: stop
                st["deadlock"] = len(jobs)
                break
            now = max(nxt, now + 1e-3)
            continue

        dec = sorted((a for a in cand if a.decoding), key=lambda a: (a.last_served, a.id))
        pre = [a for a in cand if not a.decoding and a.pend > 0]
        mw = P["max_wait_s"]
        if P["order"] == "fifo":
            pre.sort(key=lambda a: (a.t_submit, a.id))
        elif P["order"] == "srpt":
            pre.sort(key=lambda a: (0 if now - a.t_submit > 60.0 else 1, a.t_submit if now - a.t_submit > 60.0 else a.pend, a.id))
        else:
            pre.sort(key=lambda a: (a.last_served, a.id))
        sel_d, parts = [], []                                               # decoding contexts; (agent, prompt rows)
        n_batch = P["n_batch"]
        rows = 0
        s_pos = s_fill = 0.0
        d_pos = 0
        W = C.window

        def add_dec(a):
            nonlocal rows, s_pos, s_fill, d_pos
            rows += 1
            s_pos += a.ctx
            d_pos += a.ctx
            s_fill += min(a.ctx, W) / W

        def pre_terms(a, n):
            lo, hi = a.ctx, a.ctx + n
            pos = n * (lo + hi) / 2.0
            if hi <= W:
                fill = pos / W
            elif lo >= W:
                fill = n
            else:
                k = W - lo
                fill = k * (lo + W) / 2.0 / W + (n - k)
            return pos, fill

        if P["budget_ms"] > 0:
            T = P["budget_ms"]
            if P["aging"]:
                order = sorted(dec + pre, key=lambda a: (a.t_touch, a.id))
            else:
                order = dec + pre
            n_pre = 0
            for a in order:
                if rows >= n_batch:
                    break
                forced = mw > 0 and now - a.t_touch >= mw
                if a.decoding:
                    t = C.step_ms(rows + 1, s_pos + a.ctx, s_fill + min(a.ctx, W) / W, n_pre, d_pos + a.ctx)
                    if t <= T or forced or rows == 0:
                        add_dec(a)
                        sel_d.append(a)
                        st["forced"] += forced and t > T
                    elif P["aging"]:
                        break                                               # strict order: nobody passes the one that waited longest
                    else:
                        continue
                else:
                    room = min(a.pend, n_batch - rows)
                    lo_n, hi_n = 0, room
                    while lo_n < hi_n:                                      # most rows of this prompt that keep the pass under the budget
                        mid = (lo_n + hi_n + 1) // 2
                        pp, ff = pre_terms(a, mid)
                        if C.step_ms(rows + mid, s_pos + pp, s_fill + ff, n_pre + mid, d_pos) <= T:
                            lo_n = mid
                        else:
                            hi_n = mid - 1
                    n = lo_n
                    least = min(room, P["prefill_min"])
                    if n < least:
                        if forced or rows == 0 or (n_pre == 0 and not P["aging"]):
                            n = least                                       # prompts always advance: the first in order gets prefill_min
                            st["forced"] += forced
                        else:
                            break
                    if n <= 0:
                        continue
                    pp, ff = pre_terms(a, n)
                    rows += n
                    n_pre += n
                    s_pos += pp
                    s_fill += ff
                    parts.append((a, n))
        else:
            if P["cap"] > 0 and len(dec) > P["cap"]:
                keep = dec[:P["cap"]]
                if mw > 0:
                    late = [a for a in dec[P["cap"]:] if now - a.t_touch >= mw]
                    st["forced"] += len(late)
                    keep += late
                dec = keep
            for a in dec[:n_batch]:
                add_dec(a)
                sel_d.append(a)
            n_d = len(sel_d)
            if pre:
                budget = min(n_batch - n_d, P["chunk"] if n_d > 0 else n_batch)
                mix = P["mix"]
                in_order = P["order"] != "share"
                if mix and n_d > 0 and budget > 0:
                    backlog = sum(a.pend for a in pre)
                    oldest = max(now - a.t_submit for a in pre)

                    def sit_out():
                        nonlocal rows, s_pos, s_fill, d_pos, budget
                        sel_d.clear()
                        rows = 0
                        s_pos = s_fill = 0.0
                        d_pos = 0
                        budget = min(n_batch, budget + n_d)
                    if mix[0] == "decode_first":
                        budget = min(budget, mix[1])
                    elif mix[0] == "prefill_first":
                        if backlog >= mix[1] and ponly_run < mix[2]:
                            sit_out()
                    elif mix[0] == "split":
                        if since_prefill >= mix[2] and (backlog >= mix[1] or oldest * 1e3 >= mix[3]):
                            sit_out()
                        else:
                            budget = 0
                got = {}
                share = budget if in_order else max(1, budget // len(pre))
                for ps in (0, 1):
                    for a in pre:
                        if budget <= 0:
                            break
                        n = min(a.pend - got.get(a.id, 0), budget, share if ps == 0 else budget)
                        if n > 0:
                            got[a.id] = got.get(a.id, 0) + n
                            budget -= n
                for a in pre:
                    n = got.get(a.id, 0)
                    if n > 0:
                        pp, ff = pre_terms(a, n)
                        rows += n
                        s_pos += pp
                        s_fill += ff
                        parts.append((a, n))
        n_d, n_p = len(sel_d), rows - len(sel_d)
        if rows == 0:
            now += 1e-3
            continue
        if clock_mhz:
            x = now / 60.0
            i = int(x)
            pts = [1410.0] + list(clock_mhz)
            C.thermal = 1410.0 / (pts[i] + (x - i) * (pts[i + 1] - pts[i]) if i + 1 < len(pts) else pts[-1])
        dur = C.step_ms(rows, s_pos, s_fill, n_p, d_pos) / 1e3
        t_begin = now
        now += dur
        tick += 1
        st["steps"] += 1
        st["busy"] += dur
        st["dec_time"] += dur * n_d
        st["pure" if n_p == 0 else "mixed" if n_d else "ponly"] += 1
        for bi, (lo, hi, _) in enumerate(ROW_BUCKETS):
            if lo <= n_d <= hi:
                hist_t[bi] += dur
                hist_n[bi] += 1
                break
        area[0] += used[0] * dur
        area[1] += used[1] * dur
        since_prefill = 0 if n_p > 0 else min(since_prefill + 1, 1 << 20)
        ponly_run = ponly_run + 1 if (n_d == 0 and n_p > 0) else 0
        for a in sel_d:
            g = now - a.t_touch
            if g > a.max_gap: a.max_gap = g
            a.t_touch, a.last_served = now, tick
            a.ctx += 1
            a.done_gen += 1
            a.run_tokens += 1
            a.gen_total += 1
            st["gen"] += 1
            if a.done_gen >= a.gen:
                gaps.append(a.max_gap)
                a.max_gap = 0.0
                finish(a, now)
        for a, n in parts:
            g = now - a.t_touch
            if g > a.max_gap: a.max_gap = g
            a.t_touch, a.last_served = now, tick
            if not a.scheduled:
                a.scheduled = True
                if not a.rebuild:
                    queue_w.append(t_begin - a.t_submit)
            a.ctx += n
            a.pend -= n
            st["prompt"] += n
            if a.rebuild:
                st["rebuild_rows"] += n
            if not snap[0] and a.ctx >= prefix:
                snap[0] = True
            if a.pend == 0:
                if a.rebuild or a.gen <= 0:
                    finish(a, now)
                else:
                    a.done_gen = 1
                    a.gen_total += 1
                    a.run_tokens += 1
                    st["gen"] += 1
                    a.t_ttft = now
                    ttfts.append(now - a.t_submit)
                    if a.gen <= 1:
                        gaps.append(a.max_gap)
                        a.max_gap = 0.0
                        finish(a, now)
                    else:
                        a.decoding = True
    wall = max([now] + [a.t_end for a in ags])
    for a in jobs.values():                                                 # jobs cut off by a deadlock stop
        gaps.append(max(a.max_gap, now - a.t_touch))
    rates = [a.gen_total / a.job_time if a.job_time > 0 else 0.0 for a in ags]
    jain = (sum(rates) ** 2 / (len(rates) * sum(r * r for r in rates))) if any(rates) else 0.0
    done = [a.t_end - a.t_start for a in ags if a.fin and a.k >= len(a.turns)]
    busy = st["busy"]
    out = dict(
        SIMULATED=True, agents=agents, policy=policy, resid=resid, cap=cap, compaction=compaction, thermal=thermal, gen_scale=gen_scale,
        prompt_scale=prompt_scale, time_limit=time_limit, max_turns=max_turns,
        wall_s=round(wall, 1), generated_tok_s=round(st["gen"] / wall, 2), prompt_tok_s=round(st["prompt"] / wall, 2),
        prompt_per_gen=round(st["prompt"] / max(1, st["gen"]), 2), reprefill_share=round((st["rebuild_rows"] + st["lost_rows"]) / max(1, st["prompt"]), 3),
        gpu_busy_share=round(busy / wall, 3), steps=st["steps"], ms_per_step=round(busy * 1e3 / max(1, st["steps"]), 1),
        mean_decode_rows=round(st["dec_time"] / busy, 2) if busy else 0, step_kinds=[st["pure"], st["mixed"], st["ponly"]],
        decode_rows_hist={ROW_BUCKETS[i][2]: [hist_n[i], round(hist_t[i] / busy, 3) if busy else 0] for i in range(len(ROW_BUCKETS))},
        queue_s=dict(p50=round(pct(queue_w, .5), 2), p95=round(pct(queue_w, .95), 2), max=round(max(queue_w, default=0), 2)),
        ttft_s=dict(p50=round(pct(ttfts, .5), 2), p95=round(pct(ttfts, .95), 2), max=round(max(ttfts, default=0), 2)),
        tpot_ms=dict(p50=round(pct(tpots, .5), 1), p95=round(pct(tpots, .95), 1), max=round(max(tpots, default=0), 1)),
        service_gap_s=dict(p50=round(pct(gaps, .5), 2), p95=round(pct(gaps, .95), 2), max=round(max(gaps, default=0), 2)),
        mem_wait_s=dict(n=len(mem_w), p95=round(pct(mem_w, .95), 2), max=round(max(mem_w, default=0), 2)),
        turns_done=sum(a.turns_done for a in ags), turns_per_agent=dict(min=min(a.turns_done for a in ags), p50=pct([a.turns_done for a in ags], .5)),
        completed_agents=len(done), completion_s=dict(p50=round(pct(done, .5), 1), max=round(max(done, default=0), 1)),
        fairness_jain=round(jain, 3), compactions=st["compactions"], forced_rows=st["forced"],
        kv=dict(pool_pages=[cap_g, cap_l], global_gib_mean=round(area[0] / max(busy, 1e-9) * g_page_b / 2 ** 30, 2), global_gib_peak=round(peak[0] * g_page_b / 2 ** 30, 2),
                local_gib_mean=round(area[1] / max(busy, 1e-9) * l_page_b / 2 ** 30, 2), local_gib_peak=round(peak[1] * l_page_b / 2 ** 30, 2),
                host_gib_peak=round(host_peak[0] / 2 ** 30, 2), transfer_gib=round(st["xfer_bytes"] / 2 ** 30, 2), evictions=st["evictions"], restores=st["restores"],
                restores_within_5s=st["pingpong"], rotated_out=st["rot_out"], dropped=st["drops"], lost_rows=st["lost_rows"], mem_waits=st["mem_waits"],
                overflow=st["overflow"], deadlock=st.get("deadlock", 0)))
    return out


# ---- validation ----------------------------------------------------------------------------------------------------
def validate(args):
    C = Cost(args.cost)
    v = C.j["_validation_points"]
    print("SIMULATED vs MEASURED. 1. Pure decode, synthetic grid (forks, 8 steps per cell, cool): model ms (measured ms, error %)")
    errs, errs_nofb = [], []
    for ctx in ("2048", "8192", "32768", "65536"):
        line = []
        for d, m in zip((1, 8, 16, 32, 64, 128), v["decode_grid_ms"][ctx]):
            c = int(ctx)
            t = C.step_ms(d, d * c, d, 0, d * c)
            e = (t - m) / m * 100
            errs.append(abs(e))
            if d * c <= C.fb_pos:
                errs_nofb.append(abs(e))
            line.append("%6.1f (%6.1f, %+5.1f)" % (t, m, e))
        print("  ctx %6s: %s" % (ctx, "  ".join(line)))
    print("  mean |error| %.1f %%, max %.1f %% over 24 cells; without the 3 workspace-fallback cells: mean %.1f %%, max %.1f %%" %
          (sum(errs) / len(errs), max(errs), sum(errs_nofb) / len(errs_nofb), max(errs_nofb)))
    print("2. Prefill of one sequence, chunks at a start position (synthetic): model ms (measured, error %)")
    errs = []
    for pos in ("0", "8192", "32768"):
        line = []
        for n, m in zip((256, 512, 1024, 2048), v["prefill_ms"][pos]):
            # a cell is the mean over the chunks that fill 2,048 positions from the start position
            ts = []
            for k in range(2048 // n):
                lo = int(pos) + k * n
                pp = n * (lo + lo + n) / 2.0
                ff = sum(min(lo + i, C.window) for i in range(n)) / C.window
                ts.append(C.step_ms(n, pp, ff, n))
            t = sum(ts) / len(ts)
            e = (t - m) / m * 100
            errs.append(abs(e))
            line.append("%7.1f (%7.1f, %+5.1f)" % (t, m, e))
        print("  at %6s: %s" % (pos, "  ".join(line)))
    print("  mean |error| %.1f %%, max %.1f %% over 12 cells" % (sum(errs) / len(errs), max(errs)))
    print("3. Sustained decode, 64 sequences, throttled (independent of the tables; thermal factor = 1410 / clock at the end of the window):")
    errs = []
    for ctx, mhz, m in v["sustained64"]["windows"]:
        t = Cost(args.cost, 1410.0 / mhz).step_ms(64, 64 * ctx, 64, 0, 64 * ctx)
        errs.append((t - m) / m * 100)
    print("  error %% per window: %s; mean |error| %.1f %%" % (" ".join("%+.0f" % e for e in errs), sum(abs(e) for e in errs) / len(errs)))
    print("4. Trace replays on the real engine (old-model session shapes; GPU throttled from about 40 s on). Thermal factor = 1410 / clock,")
    print("   the clock interpolated between the 14 one-a-minute readings of the run; nothing else is fitted. SIMULATED / MEASURED (error %):")
    rows = []
    for name, m in v["replay"].items():
        if name.startswith("_"):
            continue
        th = sum(1410.0 / c for c in m["clock_mhz"]) / len(m["clock_mhz"])
        r = simulate(agents=27 * m["replicate"], policy="cont", time_limit=840.0, clock_mhz=m["clock_mhz"], cost_path=args.cost)
        flat = simulate(agents=27 * m["replicate"], policy="cont", time_limit=840.0, thermal=th, cost_path=args.cost)
        cool = simulate(agents=27 * m["replicate"], policy="cont", time_limit=840.0, thermal=1.0, cost_path=args.cost)
        def e(a, b):
            return "%.1f / %.1f (%+.0f %%)" % (a, b, (a - b) / b * 100)
        print("  %s, thermal factor following the logged clock (mean %.2f):" % (name, th))
        print("    generated tok/s %s; prompt tok/s %s; ms/step %s; mean decode rows %s" %
              (e(r["generated_tok_s"], m["generated_tok_s"]), e(r["prompt_tok_s"], m["prompt_tok_s"]), e(r["ms_per_step"], m["ms_per_step"]), e(r["mean_decode_rows"], m["mean_decode_rows"])))
        print("    turns %s; steps %s; TTFT p50 s %s, p95 %s; TPOT p50 ms %s, p95 %s; busy share %s" %
              (e(r["turns_done"], m["turns"]), e(r["steps"], m["steps"]), e(r["ttft_s"]["p50"], m["ttft_p50_s"]), e(r["ttft_s"]["p95"], m["ttft_p95_s"]),
               e(r["tpot_ms"]["p50"], m["tpot_p50_ms"]), e(r["tpot_ms"]["p95"], m["tpot_p95_ms"]), e(r["gpu_busy_share"], m["gpu_busy_share"])))
        print("    with one constant factor %.2f instead: generated %.1f tok/s, TTFT p95 %.1f s" % (th, flat["generated_tok_s"], flat["ttft_s"]["p95"]))
        print("    the same load on a cool GPU (thermal 1.0, SIMULATED, no measurement exists): generated %.1f tok/s, prompt %.1f tok/s" % (cool["generated_tok_s"], cool["prompt_tok_s"]))
        rows.append((name, th, r, m))
    if args.out:
        json.dump([dict(name=n, thermal=th, simulated=r, measured=m) for n, th, r, m in rows], open(args.out, "w"), indent=1)


# ---- sweeps --------------------------------------------------------------------------------------------------------
AGENTS = (32, 64, 128, 256, 512, 1024)
MAIN = ["cont", "fixed8", "fixed16", "fixed32", "fixed64", "fixed128", "cap8", "cap16", "cap32", "cap64", "cap128", "budget100", "budget150", "budget250",
        "budget400", "aging150", "aging250", "aging400", "chunk256", "chunk512", "chunk2048", "split", "split_1", "decode_first", "prefill_first", "fifo",
        "srpt", "cap64_chunk256", "budget250_fifo", "budget250_srpt", "budget400_srpt", "cap64_srpt", "cap128_srpt"]


def cells(which, thermal):
    out = []
    if which in ("main", "all"):       # policy x agents, the SAME WORK for every policy (the first 6 turns of every session), 8K cap
        out += [dict(agents=n, policy=p, cap=8192, time_limit=0.0, max_turns=6, thermal=thermal, resid="tau2_rot") for n in AGENTS for p in MAIN]
    if which in ("adm", "all"):        # admission width with the prompt order and the budget (same work as 'main')
        out += [dict(agents=n, policy=p, cap=8192, time_limit=0.0, max_turns=6, thermal=thermal, resid="tau2_rot") for n in AGENTS
                for p in ("fixed256", "fixed128_srpt", "fixed256_srpt", "fixed128_budget400_srpt", "fixed256_budget400_srpt")]
        out += [dict(agents=n, policy=p, cap=8192, time_limit=0.0, max_turns=6, thermal=thermal, resid="lazy") for n in (512, 1024)
                for p in ("fixed128_srpt", "fixed256_srpt", "srpt")]
    if which in ("ctx", "all"):        # context cap: whole sessions for one hour (compactions need long sessions)
        out += [dict(agents=n, policy=p, cap=c, time_limit=3600.0, thermal=thermal, resid="tau2_rot")
                for c in (8192, 32768, 65536) for n in AGENTS for p in ("cont", "srpt", "cap64", "budget250_srpt", "aging400", "chunk256")]
    if which in ("scale", "all"):      # sensitivity to the turn shape (Muse's is not measured)
        out += [dict(agents=n, policy=p, cap=8192, time_limit=0.0, max_turns=6, thermal=thermal, resid="tau2_rot", gen_scale=g, prompt_scale=q)
                for n in (64, 256) for p in ("cont", "srpt", "budget250_srpt") for g, q in ((1.0, 1.0), (2.0, 1.0), (4.0, 1.0), (1.0, 0.5), (1.0, 2.0), (4.0, 0.5))]
    if which in ("resid", "all"):      # residency policies where memory is short
        out += [dict(agents=n, policy="cont", cap=c, time_limit=1800.0, thermal=thermal, resid=r)
                for (n, c) in ((512, 8192), (1024, 8192), (256, 32768), (512, 32768), (128, 65536), (256, 65536)) for r in ("lazy", "tau2", "tau2_rot", "rot", "rot60", "thrash", "drop")]
        out += [dict(agents=n, policy="srpt", cap=8192, time_limit=1800.0, thermal=thermal, resid=r) for n in (512, 1024) for r in ("lazy", "tau2_rot", "rot60")]
    return out


def _run(kw):
    return simulate(**kw)


def sweep(args):
    import multiprocessing as mp
    os.makedirs(args.out, exist_ok=True)
    for which in args.set.split(","):
        for th_name, th in (("sustained", 1.5), ("cool", 1.0)):
            if th_name == "cool" and which not in ("main", "adm"):
                continue
            cs = cells(which, th)
            for c in cs:
                c["cost_path"] = args.cost
            with mp.Pool(args.jobs) as pool:
                res = pool.map(_run, sorted(cs, key=lambda c: -c["agents"]), chunksize=1)
            path = os.path.join(args.out, "%s_%s.json" % (which, th_name))
            json.dump(dict(SIMULATED=True, note="scripts/muse_sched_sim.py; old-model session shapes; thermal factor %.2f" % th, cells=res), open(path, "w"), indent=0)
            print("wrote %s (%d cells)" % (path, len(res)))


def table(args):
    """Markdown: policy x agents from a sweep file."""
    d = json.load(open(args.file))
    cs = [c for c in d["cells"] if (not args.cap or c["cap"] == args.cap) and (not args.agents_only or c["agents"] == args.agents_only) and c["gen_scale"] == 1.0 and c["prompt_scale"] == 1.0]
    ns = sorted({c["agents"] for c in cs})
    pols = []
    for c in cs:
        k = c["policy"] if args.key == "policy" else c["resid"]
        if k not in pols:
            pols.append(k)
    print("SIMULATED (%s). Cell: generated tok/s | mean decode rows | TTFT p95 s | TPOT p95 ms | longest service gap s" % d["note"])
    print("| %s | %s |" % (args.key, " | ".join(str(n) for n in ns)))
    print("|---|" + "---|" * len(ns))
    for p in pols:
        row = []
        for n in ns:
            c = next((c for c in cs if c["agents"] == n and (c["policy"] if args.key == "policy" else c["resid"]) == p), None)
            row.append("-" if not c else "%.0f \\| %.0f \\| %.0f \\| %.0f \\| %.0f" % (c["generated_tok_s"], c["mean_decode_rows"], c["ttft_s"]["p95"], c["tpot_ms"]["p95"], c["service_gap_s"]["max"]))
        print("| %s | %s |" % (p, " | ".join(row)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["validate", "one", "sweep", "table", "policies"])
    ap.add_argument("--cost", default=COST)
    ap.add_argument("--agents", type=int, default=54)
    ap.add_argument("--policy", default="cont")
    ap.add_argument("--resid", default="lazy")
    ap.add_argument("--cap", type=int, default=0, help="context cap (0: the logged compactions)")
    ap.add_argument("--time-limit", type=float, default=840.0)
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--gen-scale", type=float, default=1.0)
    ap.add_argument("--prompt-scale", type=float, default=1.0)
    ap.add_argument("--tool-scale", type=float, default=1.0)
    ap.add_argument("--thermal", type=float, default=1.0)
    ap.add_argument("--pool-gib", type=float, default=None)
    ap.add_argument("--host-gib", type=float, default=None)
    ap.add_argument("--set", default="main,adm,ctx,scale,resid")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--key", default="policy")
    ap.add_argument("--agents-only", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "validate":
        validate(a)
    elif a.cmd == "policies":
        for k, v in POLICIES.items():
            print("%-16s %s" % (k, v))
        for k, v in RESID.items():
            print("resid %-10s %s" % (k, v))
    elif a.cmd == "one":
        r = simulate(agents=a.agents, policy=a.policy, resid=a.resid, cap=a.cap, time_limit=a.time_limit, max_turns=a.max_turns, gen_scale=a.gen_scale,
                     prompt_scale=a.prompt_scale, tool_scale=a.tool_scale, thermal=a.thermal, cost_path=a.cost, pool_gib=a.pool_gib, host_gib=a.host_gib)
        print(json.dumps(r, indent=1))
    elif a.cmd == "sweep":
        sweep(a)
    elif a.cmd == "table":
        table(a)


if __name__ == "__main__":
    main()
