#!/usr/bin/env python3
"""Where the wall time of a load job goes: a non-overlapping split of the job's wall time, plus the figures around it.

usage: time_budget.py <job dir> [more job dirs] [--out DIR] [--pure-decode 8:51.6,16:65.0,32:94.5]

Reads (never writes into the job directory):
  stats_before.json / stats_after.json   /v1/stats of housho-serve (src/server/serve.cpp, counters of src/scheduler/scheduler.cpp)
  serve/ledger/s*.json, s*.turns.jsonl   per-session ledger (scheduler accounts, session start/end, turn ends)
  serve/s*/session.json                  agent result (llm_s, exec_s, rebuild_s, ...) and the tool-call trace (t, dur_s)
  serve/telemetry.csv                    0.5 s samples of the GPU (clock, throttle reason, tok_s)
  harbor/*/result.json                   phase times of the harness (verifier)
Writes <out>/<job>.time_budget.json and .md (default out: <parent of the job dir>/_analysis) and prints the markdown.

Every number carries a kind:
  MEASURED   a counter or a timestamp difference, as logged
  DERIVED    arithmetic on measured values (the formula is given)
  ESTIMATED  comes out of a model (the model and its error are given)
Missing inputs give null, never 0.

What the counters mean (read from the sources):
  busy_s         sum over scheduler steps of the time inside Engine::decode() only. Sampling, readback of logits,
                 on_logits callbacks, commands and everything between two steps is NOT in it.
  steps          all steps; decode_steps / decode_step_s: steps with at least one decoding row, and their time.
  batch_time_s   sum of (step time x decoding rows): batch_time_s / busy_s is the TIME-weighted mean of decoding rows.
  decode_tokens  sampled tokens (the first token of a call is sampled from the last prompt row, so the decoding rows
                 are decode_tokens minus one per generate call).
  prefill_tokens prompt rows evaluated. A step mixes decoding rows and prompt rows and has ONE duration: there is no
                 GPU time per kind in the logs.
  ledger gpu_step_s       per session: time of the steps that had a row of it (overlaps between sessions)
  ledger gpu_row_share_s  per session: step time x its rows / all rows (sums to busy_s)
  llm_s          agent: wall time inside generate calls (prompt evaluation + generation + waiting for steps)
  rebuild_s      agent: wall time of compaction rebuilds (building the text + evaluating it again)
  exec_s         session: wall time waiting for the harness to run a tool call (relay round trip)

Attribution of step time to decode / prefill (ESTIMATED), model: step = a + b * decode_rows + c * prompt_rows.
  E1 (used): c = sum(rebuild_s) / sum(compact_evaluated), measured in the same job and thermal state (slightly high:
     it contains the decoding rows that shared those steps and the host part of the rebuild);
     prefill = c * prefill_tokens, decode = busy_s - prefill.
  E2 (check): decode = (a * decode_steps + b * decode_rows) with a, b fitted to the pure-decode step times given with
     --pure-decode, once as given and once scaled by full clock / mean busy clock; prefill = busy_s - decode.
  error = half the spread of the decode time over E1, E2, E2 scaled.
  Rows rule (shown, not used): decode = busy_s * decode_rows / all rows. It ignores the fixed cost of a step.
"""
import csv, glob, json, os, sys
from datetime import datetime

M, D, E = "MEASURED", "DERIVED", "ESTIMATED"


def val(v, kind, how, nd=1):
    return {"value": None if v is None else round(v, nd), "kind": kind if v is not None else "MISSING", "how": how}


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def iso_ms(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1e3
    except (AttributeError, ValueError):
        return None


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def fit_line(pts):
    n = len(pts)
    sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts); sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if n < 2 or den == 0:
        return None
    b = (n * sxy - sx * sy) / den
    return (sy - b * sx) / n, b


def telemetry(path):
    try:
        rows = list(csv.DictReader(open(path)))
    except OSError:
        return None
    if rows and (None in rows[-1].values() or (len(rows) > 1 and float(rows[-1]["t_s"] or 0) < float(rows[-2]["t_s"] or 0))):
        rows.pop()                                               # the last line is cut when the server is stopped
    if not rows:
        return None
    f = lambda r, k: float(r[k] or 0)
    busy = [r for r in rows if f(r, "tok_s") > 0]
    work = [r for r in rows if f(r, "gpu_util") >= 50]
    silent = [r for r in work if f(r, "tok_s") == 0]
    mean = lambda rs, k: sum(f(r, k) for r in rs) / len(rs) if rs else None
    thr = lambda rs: sum(r["throttle"] not in ("none", "") for r in rs) / len(rs) if rs else None
    return {"samples": len(rows), "full_clock": max(f(r, "sm_clock_mhz") for r in rows),
            "clock_generating": mean(busy, "sm_clock_mhz"), "clock_working": mean(work, "sm_clock_mhz"),
            "throttle_share_generating": thr(busy), "throttle_share_working": thr(work), "throttle_share_all": thr(rows),
            "thermal_share_working": sum(r["throttle"] == "sw_thermal" for r in work) / len(work) if work else None,
            "temp_working": mean(work, "temp_c"),
            "share_generating": len(busy) / len(rows), "share_working": len(work) / len(rows),
            "share_working_no_tokens": len(silent) / len(rows)}


def analyse(job, pure):
    name = os.path.basename(os.path.normpath(job))
    s0, s1 = load(os.path.join(job, "stats_before.json")), load(os.path.join(job, "stats_after.json"))
    if s0 is None or s1 is None:
        return {"job": name, "complete": False, "missing": [n for n, s in (("stats_before.json", s0), ("stats_after.json", s1)) if s is None]}
    d = lambda k: (s1[k] - s0[k]) if k in s1 and k in s0 else None
    wall, busy, steps, dsteps, dstep_s = d("uptime_s"), d("busy_s"), d("steps"), d("decode_steps"), d("decode_step_s")
    gen, pre, bt = d("decode_tokens"), d("prefill_tokens"), d("batch_time_s")
    out = {"job": name, "complete": True, "notes": []}
    note = out["notes"].append

    # ---- sessions: ledger, agent result, tool trace --------------------------------------------------------------
    sess = []
    for lp in sorted(glob.glob(os.path.join(job, "serve", "ledger", "s*.json"))):
        L = load(lp)
        if not L or L.get("schema") != "housho-ledger-1":
            continue
        sid = L["session_id"]
        S = load(os.path.join(job, "serve", sid, "session.json")) or {}
        turns = []
        try:
            for line in open(lp[:-5] + ".turns.jsonl"):
                try:
                    turns.append(json.loads(line))
                except ValueError:
                    pass
        except OSError:
            pass
        # s.t_start on the unix clock: every turn line carries both clocks
        offs = sorted(t["unix_ms"] - t["t_s"] * 1e3 for t in turns if "unix_ms" in t and "t_s" in t)
        t0 = offs[len(offs) // 2] if offs else L.get("started_unix_ms")
        trace = S.get("trace")
        tools = None
        if trace is not None and t0 is not None and all("t" in c and "dur_s" in c for c in trace):
            tools = union([(t0 + c["t"] * 1e3, t0 + (c["t"] + c["dur_s"]) * 1e3) for c in trace])
        sess.append({"id": sid, "task": L.get("task_id"), "L": L, "R": S.get("result"), "turns": turns, "tools": tools,
                     "start": L.get("started_unix_ms") or L.get("created_unix_ms"), "end": L.get("ended_unix_ms") or L.get("written_unix_ms")})
    n_sess = len(sess)
    led = lambda *ks: [__import__("functools").reduce(lambda a, k: a.get(k) if isinstance(a, dict) else None, ks, s["L"]) for s in sess]
    tot = lambda xs: sum(xs) if xs and all(x is not None for x in xs) else None
    res = lambda k: tot([(s["R"] or {}).get(k) for s in sess])

    # ---- attribution model ---------------------------------------------------------------------------------------
    calls = tot([(s["R"] or {}).get("turns") for s in sess])
    closes = res("think_closes")
    n_calls = calls + closes if calls is not None and closes is not None else None
    dec_rows = gen - n_calls if n_calls is not None else gen
    rebuild_s, comp_eval = res("rebuild_s"), res("compact_evaluated")
    tel = telemetry(os.path.join(job, "serve", "telemetry.csv"))
    c1 = rebuild_s / comp_eval if rebuild_s and comp_eval else None
    est = {}
    if c1 is not None:
        est["E1 rebuild-calibrated"] = busy - min(busy, c1 * pre)
    ab = fit_line(pure)
    if ab:
        base = ab[0] * dsteps / 1e3 + ab[1] * dec_rows / 1e3
        est["E2 pure-decode curve"] = min(busy, base)
        if tel and tel["clock_working"]:
            est["E2 scaled by clock"] = min(busy, base * tel["full_clock"] / tel["clock_working"])
    est_rows = busy * dec_rows / (dec_rows + pre) if dec_rows + pre else None
    decode_s = est.get("E1 rebuild-calibrated", est.get("E2 scaled by clock", est.get("E2 pure-decode curve")))
    err = (max(est.values()) - min(est.values())) / 2 if len(est) > 1 else None
    rule = "E1" if "E1 rebuild-calibrated" in est else "E2" if est else None
    prefill_s = busy - decode_s if decode_s is not None else None
    c_used = prefill_s / pre if prefill_s is not None and pre else None
    # prefill by kind (ledger), as shares of the scheduler's prefill_tokens
    p_tot = tot(led("prefill", "total"))
    p_re = None
    if p_tot:
        re_parts = [tot(led("prefill", "recomputed", k)) for k in ("compaction_rebuild", "thinking_strip", "fork")]
        p_re = sum(re_parts) if all(x is not None for x in re_parts) else None
    re_share = p_re / p_tot if p_re is not None and p_tot else None
    re_s = prefill_s * re_share if prefill_s is not None and re_share is not None else None
    new_s = prefill_s - re_s if re_s is not None else None

    # ---- transfers -----------------------------------------------------------------------------------------------
    mem = s1.get("memory") or {}
    moved = [mem.get(k) for k in ("bytes_to_gpu", "bytes_to_host", "evictions", "restores")]
    xfer = 0.0 if all(x == 0 for x in moved) else None             # bytes are counted, their time is not
    xfer_how = ("bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place" if xfer == 0.0
                else "bytes moved (%s) but no time counter exists; the time is inside decode/prefill/other" % moved)

    # ---- idle: outside the sessions, every agent in a tool, the rest ---------------------------------------------
    idle = wall - busy
    first = [x for x in led("gpu", "first_step_unix_ms") if x]
    last = [x for x in led("gpu", "last_step_unix_ms") if x]
    w0, w1 = (min(first), max(last)) if first and last else (None, None)
    m0 = m1 = None
    try:                                                          # stats files are written when the counters are read
        m0 = os.path.getmtime(os.path.join(job, "stats_before.json")) * 1e3
        m1 = os.path.getmtime(os.path.join(job, "stats_after.json")) * 1e3
        if abs((m1 - m0) / 1e3 - wall) > 2.0:
            note("file times of stats_before/after (%.1f s apart) do not match uptime (%.1f s): startup and teardown are not split" % ((m1 - m0) / 1e3, wall))
            m0 = m1 = None
    except OSError:
        pass
    startup = (w0 - m0) / 1e3 if m0 and w0 else None
    tail = (m1 - w1) / 1e3 if m1 and w1 else None
    outside = wall - (w1 - w0) / 1e3 if w0 else None
    ver_end = [iso_ms(((load(p) or {}).get("verifier") or {}).get("finished_at")) for p in glob.glob(os.path.join(job, "harbor", "*", "result.json"))]
    ver_end = [x for x in ver_end if x]
    tail_verifier = max(0.0, min(m1, max(ver_end)) - w1) / 1e3 if tail is not None and ver_end else None

    all_tool = none_alive = runnable = None
    conc = {}
    have_tools = n_sess > 0 and all(s["tools"] is not None and s["start"] and s["end"] for s in sess)
    if w0 and have_tools:
        ev = []
        for s in sess:
            ev += [(s["start"], 0, 1), (s["end"], 0, -1)]
            for a, b in s["tools"]:
                a, b = max(a, s["start"]), min(b, s["end"])
                if b > a:
                    ev += [(a, 1, 1), (b, 1, -1)]
        ev.sort()
        live = tool = 0
        all_tool = none_alive = runnable = 0.0
        prev = w0
        for t, kind, dlt in ev:
            a, b = max(prev, w0), min(t, w1)
            if b > a:
                dt = (b - a) / 1e3
                if live == 0: none_alive += dt
                elif tool >= live: all_tool += dt
                else:
                    runnable += dt
                    conc[live - tool] = conc.get(live - tool, 0.0) + dt
            prev = max(prev, t)
            if kind == 0: live += dlt
            else: tool += dlt
    other_rt = runnable - busy if runnable is not None else None
    if other_rt is not None and other_rt < 0:
        note("runnable time from the timeline (%.1f s) is below busy_s (%.1f s): clocks or trace incomplete" % (runnable, busy))

    P = lambda x: None if x is None or not wall else round(100 * x / wall, 2)
    rows = []
    def row(key, label, v, kind, how):
        rows.append({"key": key, "label": label, "s": None if v is None else round(v, 1), "pct_wall": P(v), "kind": kind if v is not None else "MISSING", "how": how})
    err_txt = (" +-%.0f s" % err) if err is not None else " (error unknown: one estimate only)"
    row("decode", "decode", decode_s, E, "busy_s - c*prefill_tokens, c=%s ms/token (%s)%s" % ("%.3f" % (c_used * 1e3) if c_used else "?", rule, err_txt))
    row("prefill_new", "new prefill", new_s, E, "c*prefill_tokens x (1 - ledger share of recomputed tokens)%s" % (" (share %.3f)" % (1 - re_share) if re_share is not None else ""))
    row("prefill_again", "re-prefill after compaction", re_s, E, "c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork%s" % (" (%.3f)" % re_share if re_share is not None else ""))
    row("transfers", "state and KV transfers (host<->GPU)", xfer, D, xfer_how)
    row("idle_all_in_tool", "GPU idle: every live agent waits for a tool", all_tool, D, "timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step]")
    split_tail = startup is not None and tail is not None
    if split_tail:
        row("idle_startup", "GPU idle: before the first step", startup, D, "first_step_unix_ms - time of stats_before.json")
        row("idle_teardown", "GPU idle: after the last step (verifier, teardown)", tail, D, "time of stats_after.json - last_step_unix_ms%s" % (" (of it %.1f s until the last verifier finished)" % tail_verifier if tail_verifier is not None else ""))
    else:
        row("idle_outside", "GPU idle: before the first and after the last step", outside, D, "wall - (last_step - first_step)")
    row("idle_no_session", "GPU idle: no session alive between steps (between trials)", none_alive, D, "timeline: no session between started and ended")
    row("other_runtime", "other runtime + scheduler idle with runnable work (not separable)", other_rt, D,
        "time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step")
    known = [r["s"] for r in rows]
    if all(x is not None for x in known):
        out["split_sum_s"] = round(sum(known), 1)
        out["split_sum_pct"] = round(100 * sum(known) / wall, 2)
    else:
        left = wall - sum(x for x in known if x is not None)
        row("unseparated", "not separable with the files present", left, D, "wall - the rows above that have a value")
        out["split_sum_pct"] = 100.0
    out["split"] = rows

    # ---- measured totals -----------------------------------------------------------------------------------------
    mean_rows_time = bt / busy if busy else None
    out["totals"] = {
        "wall_s": val(wall, M, "uptime_s after - before"),
        "gpu_busy_s": val(busy, M, "busy_s (time inside Engine::decode)"),
        "gpu_idle_s": val(idle, D, "wall - busy_s"),
        "gpu_idle_share": val(idle / wall, D, "(wall - busy_s) / wall", 3),
        "generated_tokens": val(gen, M, "decode_tokens", 0), "prefill_tokens": val(pre, M, "prefill_tokens", 0),
        "prefill_per_generated": val(pre / gen if gen else None, D, "prefill_tokens / decode_tokens", 2),
        "steps": val(steps, M, "steps", 0), "decode_steps": val(dsteps, M, "decode_steps", 0),
        "prefill_only_steps": val(steps - dsteps, D, "steps - decode_steps", 0),
        "prefill_only_step_s": val(busy - dstep_s, D, "busy_s - decode_step_s"),
        "ms_per_step": val(1e3 * busy / steps if steps else None, D, "busy_s / steps"),
        "tok_s_wall": val(gen / wall, D, "decode_tokens / wall"),
        "tok_s_busy": val(gen / busy if busy else None, D, "decode_tokens / busy_s"),
        "tok_s_in_decode_time": val(gen / decode_s if decode_s else None, E, "decode_tokens / estimated decode time"),
        "decode_ms_per_decode_step": val(1e3 * decode_s / dsteps if decode_s and dsteps else None, E, "estimated decode time / decode_steps"),
        "tool_wait_per_agent_sum_s": val(tot(led("exec_s")), M, "sum of session exec_s (overlaps other agents' compute; not in the split)"),
        "llm_per_agent_sum_s": val(res("llm_s"), M, "sum of agent llm_s (overlapping)"),
        "rebuild_per_agent_sum_s": val(rebuild_s, M, "sum of agent rebuild_s (overlapping)"),
        "session_queue_sum_s": val(tot(led("queue_s")), M, "sum of ledger queue_s (created -> started)"),
        "mem_waits": val(d("mem_waits"), M, "scheduler mem_waits", 0), "mem_defers": val(d("mem_defers"), M, "scheduler mem_defers", 0),
        "snapshot_hits": val(d("snapshot_hits"), M, "snapshot_hits", 0),
    }
    out["attribution"] = {
        "rule_used": rule, "decode_s_by_estimate": {k: round(v, 1) for k, v in est.items()},
        "decode_s_rows_rule_not_used": None if est_rows is None else round(est_rows, 1),
        "error_s": None if err is None else round(err, 1),
        "c_ms_per_prefill_token_rebuild": None if c1 is None else round(c1 * 1e3, 3),
        "pure_decode_fit_ms": None if not ab else {"a": round(ab[0], 2), "b_per_row": round(ab[1], 3), "points": pure},
        "generate_calls": n_calls, "decode_rows": dec_rows,
        "telemetry_check_share_of_samples_working_without_tokens": None if not tel else round(tel["share_working_no_tokens"], 3),
        "prefill_share_of_wall_estimated": P(prefill_s),
    }

    # ---- decoding rows per step ----------------------------------------------------------------------------------
    rows_info = {"mean_time_weighted": val(mean_rows_time, D, "batch_time_s / busy_s", 2),
                 "mean_per_decode_step": val(dec_rows / dsteps if dsteps else None, D, "(decode_tokens - generate calls) / decode_steps", 2),
                 "distribution_measured": None}
    if conc:
        tsum = sum(conc.values())
        T = (lambda n: ab[0] + ab[1] * n) if ab else (lambda n: 1.0)
        wsum = sum(v / T(n) for n, v in conc.items())
        bk = [("1", 1, 1), ("2-4", 2, 4), ("5-8", 5, 8), ("9-16", 9, 16), ("17-32", 17, 32), (">32", 33, 10 ** 9)]
        rows_info["agents_not_in_tool_mean"] = val(sum(n * v for n, v in conc.items()) / tsum, E, "timeline: mean number of live agents outside a tool call, over the time any is (upper bound of decoding rows: includes agents evaluating a prompt)", 2)
        rows_info["buckets"] = [{"rows": b, "time_share": round(sum(v for n, v in conc.items() if lo <= n <= hi) / tsum, 3),
                                 "step_share": round(sum(v / T(n) for n, v in conc.items() if lo <= n <= hi) / wsum, 3), "kind": E}
                                for b, lo, hi in bk if any(lo <= n <= hi for n in conc)]
        rows_info["buckets_how"] = "ESTIMATED from the timeline (agents alive and not in a tool call); step_share weights time by 1/(a+b*rows) of the pure-decode fit. The scheduler keeps no histogram."
    out["decoding_rows"] = rows_info

    # ---- per-agent duty cycle ------------------------------------------------------------------------------------
    t_dec = decode_s / dsteps if decode_s and dsteps else None
    duty = []
    for s in sess:
        L, R = s["L"], s["R"] or {}
        w = L.get("wall_s")
        g = L.get("gpu") or {}
        if not w:
            continue
        f = lambda x: None if x is None else round(x / w, 3)
        gs, ex, llm, rb = g.get("gpu_step_s"), L.get("exec_s"), R.get("llm_s"), R.get("rebuild_s")
        gtok, ptok = (L.get("generated") or {}).get("total"), (L.get("prefill") or {}).get("total")
        own_gen = gtok * t_dec if t_dec is not None and gtok is not None else None
        own_pre = ptok * c_used if c_used is not None and ptok is not None else None
        behind = gs - own_gen - own_pre if None not in (gs, own_gen, own_pre) else None
        duty.append({"session": s["id"], "task": s["task"], "life_s": round(w, 1),
                     "tool_wait": f(ex), "in_gpu_steps": f(gs),
                     "waiting_for_gpu_or_host": f(llm + rb - gs if None not in (llm, rb, gs) else None),
                     "unaccounted": f(w - llm - rb - ex if None not in (llm, rb, ex) else None),
                     "generating_own_tokens_est": f(own_gen), "own_prefill_est": f(own_pre), "behind_other_agents_prefill_est": f(behind)})
    out["duty_cycle"] = {"agents": duty, "how": {
        "tool_wait": "MEASURED exec_s / life", "in_gpu_steps": "MEASURED ledger gpu_step_s / life (a step with a row of the agent is in flight)",
        "waiting_for_gpu_or_host": "DERIVED (llm_s + rebuild_s - gpu_step_s) / life: inside a model call with no step of its own in flight",
        "unaccounted": "DERIVED (life - llm_s - rebuild_s - exec_s) / life",
        "generating_own_tokens_est": "ESTIMATED generated x (estimated decode time / decode_steps) / life",
        "own_prefill_est": "ESTIMATED own prefill tokens x c / life",
        "behind_other_agents_prefill_est": "ESTIMATED in_gpu_steps - the two above: its row sits in steps made long by other agents' prompt rows"}}

    # ---- thermal -------------------------------------------------------------------------------------------------
    out["thermal"] = None if not tel else {
        "throttle_share_while_working": val(tel["throttle_share_working"], M, "telemetry samples with gpu_util >= 50 and throttle != none", 3),
        "thermal_share_while_working": val(tel["thermal_share_working"], M, "same, throttle == sw_thermal", 3),
        "throttle_share_all_samples": val(tel["throttle_share_all"], M, "all samples", 3),
        "mean_clock_mhz_while_working": val(tel["clock_working"], M, "sm_clock_mhz, gpu_util >= 50"),
        "full_clock_mhz": val(tel["full_clock"], M, "highest sm_clock_mhz in the file", 0),
        "mean_temp_c_while_working": val(tel["temp_working"], M, "temp_c, gpu_util >= 50")}

    # ---- what-if: arithmetic, not measurement --------------------------------------------------------------------
    wi = []
    def what(label, seconds, how):
        wi.append({"case": label, "tok_s": None if not seconds else round(gen / seconds, 1), "x_measured": None if not seconds else round(wall / seconds, 2), "how": how})
    what("as measured", wall, "decode_tokens / wall")
    what("no GPU idle at all", busy, "decode_tokens / busy_s")
    if all_tool is not None:
        what("no time with every agent in a tool", wall - all_tool, "wall - idle_all_in_tool")
    if re_s is not None:
        what("no re-prefill", wall - re_s, "wall - re-prefill")
        what("no re-prefill and no GPU idle", busy - re_s, "busy_s - re-prefill")
    if prefill_s is not None:
        what("no prefill of any kind (decode + idle only)", wall - prefill_s, "wall - prefill")
        what("decode only at the measured rows per step", decode_s, "estimated decode time")
    if ab and c_used is not None and gen:
        ppg = pre / gen
        for n, ms in pure:
            per_tok = ms / n / 1e3
            what("%d decoding rows, pure decode (%.1f ms/step)" % (n, ms), gen * per_tok, "rows / step time; no prefill, no idle")
            what("%d decoding rows + this job's prefill per token" % n, gen * (per_tok + ppg * c_used), "step/rows + %.2f prefill tokens x c per generated token; no idle" % ppg)
            what("%d decoding rows + this job's prefill and idle share" % n, gen * (per_tok + ppg * c_used) / (busy / wall), "the line above x busy_s / wall")
    out["what_if_arithmetic_not_measurement"] = wi
    return out


def fmt(v, nd=1):
    return "n/a" if v is None else ("%." + str(nd) + "f") % v


def markdown(o):
    if not o.get("complete"):
        return "## %s\n\nincomplete: missing %s\n" % (o["job"], ", ".join(o["missing"]))
    t = o["totals"]; g = lambda k: t[k]["value"]
    L = ["## %s" % o["job"], "",
         "wall %s s, GPU busy %s s (idle %s %%), %s generated + %s prefill tokens, %s tok/s wall, %s tok/s busy" % (
             fmt(g("wall_s")), fmt(g("gpu_busy_s")), fmt(100 * g("gpu_idle_share")), int(g("generated_tokens")), int(g("prefill_tokens")), fmt(g("tok_s_wall")), fmt(g("tok_s_busy"))), "",
         "| part of the wall time | s | % of wall | kind | how |", "|---|---:|---:|---|---|"]
    for r in o["split"]:
        L.append("| %s | %s | %s | %s | %s |" % (r["label"], fmt(r["s"]), fmt(r["pct_wall"], 2), r["kind"], r["how"]))
    L.append("| **sum** | %s | %s | | |" % (fmt(o.get("split_sum_s")), fmt(o.get("split_sum_pct"), 2)))
    a = o["attribution"]
    L += ["", "Attribution (%s): decode time by estimate %s; error +-%s s; rows rule (not used) %s s; c = %s ms per prompt token; telemetry check: %s of samples work without emitting tokens (estimated prefill %s %% of wall)." % (
        a["rule_used"], a["decode_s_by_estimate"], fmt(a["error_s"]), fmt(a["decode_s_rows_rule_not_used"]), fmt(a["c_ms_per_prefill_token_rebuild"], 3),
        fmt(a["telemetry_check_share_of_samples_working_without_tokens"], 3), fmt(a["prefill_share_of_wall_estimated"], 1)), "",
          "Not in the split (overlapping, per agent, MEASURED): tool wait %s s, model calls %s s, rebuilds %s s, session queue %s s. mem_waits %s, mem_defers %s." % (
              fmt(g("tool_wait_per_agent_sum_s")), fmt(g("llm_per_agent_sum_s")), fmt(g("rebuild_per_agent_sum_s")), fmt(g("session_queue_sum_s")), fmt(g("mem_waits"), 0), fmt(g("mem_defers"), 0)), ""]
    r = o["decoding_rows"]
    L.append("Decoding rows per step: %s time-weighted (DERIVED), %s per decode step (DERIVED); %s ms per step; decode alone %s ms per decode step and %s tok/s (ESTIMATED). Histogram: not logged." % (
        fmt(r["mean_time_weighted"]["value"], 2), fmt(r["mean_per_decode_step"]["value"], 2), fmt(g("ms_per_step")), fmt(g("decode_ms_per_decode_step")), fmt(g("tok_s_in_decode_time"))))
    if r.get("buckets"):
        L += ["", "| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |", "|---|---:|---:|"]
        L += ["| %s | %s | %s |" % (b["rows"], fmt(100 * b["time_share"]), fmt(100 * b["step_share"])) for b in r["buckets"]]
        L.append("| mean | %s | |" % fmt(r["agents_not_in_tool_mean"]["value"], 2))
    L += ["", "| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    pc = lambda x: "n/a" if x is None else "%.1f %%" % (100 * x)
    for d in o["duty_cycle"]["agents"]:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (d["session"], d["task"], fmt(d["life_s"]), pc(d["tool_wait"]), pc(d["in_gpu_steps"]), pc(d["waiting_for_gpu_or_host"]),
                                                                pc(d["generating_own_tokens_est"]), pc(d["own_prefill_est"]), pc(d["behind_other_agents_prefill_est"])))
    th = o["thermal"]
    if th:
        L += ["", "Thermal (MEASURED, telemetry): throttled %s %% of the working samples (thermal %s %%), mean clock %s of %s MHz, mean %s C." % (
            fmt(100 * th["throttle_share_while_working"]["value"]), fmt(100 * th["thermal_share_while_working"]["value"]), fmt(th["mean_clock_mhz_while_working"]["value"], 0),
            fmt(th["full_clock_mhz"]["value"], 0), fmt(th["mean_temp_c_while_working"]["value"]))]
    L += ["", "What-if: ARITHMETIC on the numbers above, NOT a measurement.", "", "| case | tok/s | x measured | how |", "|---|---:|---:|---|"]
    L += ["| %s | %s | %s | %s |" % (w["case"], fmt(w["tok_s"]), fmt(w["x_measured"], 2), w["how"]) for w in o["what_if_arithmetic_not_measurement"]]
    for n in o["notes"]:
        L.append("\nnote: " + n)
    return "\n".join(L) + "\n"


def main(argv):
    jobs, out_dir, pure = [], None, [(8, 51.6), (16, 65.0), (32, 94.5)]
    i = 0
    while i < len(argv):
        if argv[i] == "--out": out_dir = argv[i + 1]; i += 2
        elif argv[i] == "--pure-decode": pure = [(int(p.split(":")[0]), float(p.split(":")[1])) for p in argv[i + 1].split(",")]; i += 2
        else: jobs.append(argv[i]); i += 1
    if not jobs:
        sys.exit(__doc__)
    for job in jobs:
        o = analyse(job, pure)
        md = markdown(o)
        dst = out_dir or os.path.join(os.path.dirname(os.path.normpath(job)), "_analysis")
        os.makedirs(dst, exist_ok=True)
        base = os.path.join(dst, o["job"] + ".time_budget")
        with open(base + ".json", "w") as f:
            json.dump(o, f, indent=1)
            f.write("\n")
        with open(base + ".md", "w") as f:
            f.write(md)
        print(md)


if __name__ == "__main__":
    main(sys.argv[1:])
