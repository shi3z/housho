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

Time-split counters (servers that export pure_decode_step_s in /v1/stats; see Stats in include/housho/scheduler.h). When
they are in both stats files the split is built from them and the model above is only shown for comparison:
  pure_decode_step_s, mixed_step_s, prefill_only_step_s   MEASURED: every step is one of the three; they sum to busy_s.
  decode_row_share_s, prefill_new_row_share_s, prefill_again_row_share_s
                 step time x rows of the kind / rows of the step. Counted by the scheduler, but an ATTRIBUTION RULE inside
                 a step (rows of one pass are not timed apart): shown as DERIVED. "again" = rows of jobs the agent tagged
                 as compaction rebuild. pure_decode_step_s + the three shares = busy_s.
  step_plan_s, post_step_s, cmd_s   MEASURED host time of the scheduler thread before / after the decode call and in commands.
  idle_s = idle_no_job_s + idle_blocked_s   MEASURED: the scheduler asleep with no job at all / with jobs that cannot run.
  decode_rows_hist_steps, decode_rows_hist_s   MEASURED histogram of decoding rows per step.
  queue_wait / park_wait / ttft histograms     MEASURED waits per job (log-scale buckets, wait_hist_edges_s).
Without them (older servers) everything falls back to the estimates above.

Parts of the host and host/GPU boundary time (servers that export post_account_s in /v1/stats; Stats in
include/housho/scheduler.h, Engine::io_report in include/housho/engine.h). All MEASURED, counters only:
  post_step_s = post_account_s + post_history_s + token_choice_s + token_deliver_s + post_rest_s      (partition)
  token_deliver_s = deliver_logits_s + capture_s + deliver_sample_s + callback_s + finish_s + token_process_s  (partition)
  inside token_choice_s: choice_candidates_s (scheduler thread), and choice_argmax_s, choice_logits_s, host_sample_s
                 summed over the sampling threads (they can exceed token_choice_s when several threads ran)
  inside busy_s: engine_enqueue_s (of it graph_capture_s, graph_launch_s), engine_readback_s (the wait for the GPU to
                 finish the step and the copy of the argmax row), kv_host_wait_s, kv_compute_stall_s, state_sync_wait_s
  inside post_step_s: candidates_readback_s (in choice_candidates_s), logits_readback_s (in choice_logits_s + deliver_logits_s)
When present, the row "after the decode call" of the split is replaced by its parts, and a "per step" table is added.
Without them the single post_step_s row stays.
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
    # ---- time-split counters of the scheduler, when the server has them -------------------------------------------
    TS = ("pure_decode_step_s", "mixed_step_s", "prefill_only_step_s", "decode_row_share_s", "prefill_new_row_share_s", "prefill_again_row_share_s")
    measured = all(k in s0 and k in s1 for k in TS)
    est_model = {"decode_s": decode_s, "rule": rule}
    if measured:
        pure_s, mixed_dec_s = d("pure_decode_step_s"), d("decode_row_share_s")
        decode_s = pure_s + mixed_dec_s
        prefill_s = d("prefill_new_row_share_s") + d("prefill_again_row_share_s")
        rule = "scheduler counters (step kinds MEASURED, rows inside a step by row share)"
    KD = D if measured else E                                    # kind of what is computed from the decode / prefill time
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
    if measured:
        re_s, new_s = d("prefill_again_row_share_s"), d("prefill_new_row_share_s")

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
    host_keys = ("step_plan_s", "post_step_s", "cmd_s", "idle_s", "idle_no_job_s", "idle_blocked_s")
    host = measured and all(k in s0 and k in s1 for k in host_keys)
    PARTS = ("post_account_s", "post_history_s", "token_choice_s", "token_deliver_s", "post_rest_s", "token_process_s", "callback_s", "finish_s")
    parts = host and all(k in s0 and k in s1 for k in PARTS)
    if measured:
        row("decode_pure", "decode: steps with decoding rows only", pure_s, M, "pure_decode_step_s (%s steps)" % d("pure_decode_steps"))
        row("decode_mixed", "decode: decoding rows of mixed steps", mixed_dec_s, D, "decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = %.1f s MEASURED, %s steps)" % (d("mixed_step_s"), d("mixed_steps")))
        row("prefill_new", "new prefill", new_s, D, "prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = %.1f s MEASURED)" % d("prefill_only_step_s"))
        row("prefill_again", "re-prefill after compaction", re_s, D, "prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (%s of %s prompt rows)" % (d("prefill_again_rows"), d("prefill_rows")))
    if host:
        blocked_how = "idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat %.1f s, KV memory %.1f s, paused or not admitted %.1f s)" % tuple(
            (d(k) or 0.0) for k in ("idle_blocked_seat_s", "idle_blocked_kv_s", "idle_blocked_other_s"))
        row("host_plan", "scheduler: planning a step", d("step_plan_s"), M, "step_plan_s (of it rotate_s %s, defrag_s %s)" % (fmt(d("rotate_s"), 2), fmt(d("defrag_s"), 2)))
        if parts:                                                 # post_step_s by its parts (a partition: see the docstring)
            z = lambda k: d(k) or 0.0
            row("post_choice", "after decode: token choice (GPU calls, their readbacks, host sampling)", d("token_choice_s"), M,
                "token_choice_s; inside it: Engine::argmax %s s, Engine::candidates %s s, whole-vocabulary reads %s s, host sampling %s s (the last three summed over sampling threads)" % (
                    fmt(d("choice_argmax_s"), 3), fmt(d("choice_candidates_s"), 3), fmt(d("choice_logits_s"), 3), fmt(d("host_sample_s"), 3)))
            row("post_logits", "after decode: whole-vocabulary readback and capture at delivery", z("deliver_logits_s") + z("capture_s") + z("deliver_sample_s"), M,
                "deliver_logits_s %s + capture_s %s + deliver_sample_s %s (capture_topk and unchosen tokens: tests and probes, not greedy production rows)" % (
                    fmt(d("deliver_logits_s"), 3), fmt(d("capture_s"), 3), fmt(d("deliver_sample_s"), 3)))
            row("post_callback", "after decode: on_token callbacks (agent code)", d("callback_s"), M, "callback_s (%s calls)" % d("callback_calls"))
            row("post_token", "after decode: scheduler's per-token work and finishing jobs", z("token_process_s") + z("finish_s"), M,
                "token_process_s %s (stop conditions, latency records) + finish_s %s (%s jobs ended)" % (fmt(d("token_process_s"), 3), fmt(d("finish_s"), 3), d("finishes")))
            row("post_books", "after decode: accounts, histories, snapshots", z("post_account_s") + z("post_history_s") + z("post_rest_s"), M,
                "post_account_s %s + post_history_s %s (of it snapshot_copy_s %s) + post_rest_s %s; the five rows sum to post_step_s = %s" % (
                    fmt(d("post_account_s"), 3), fmt(d("post_history_s"), 3), fmt(d("snapshot_copy_s"), 3), fmt(d("post_rest_s"), 3), fmt(d("post_step_s"), 3)))
        else:
            row("host_post", "scheduler: after the decode call (sampling, readback, callbacks)", d("post_step_s"), M, "post_step_s (of it snapshot_copy_s %s)" % fmt(d("snapshot_copy_s"), 2))
        row("host_cmd", "scheduler: queued commands", d("cmd_s"), M, "cmd_s")
        row("idle_blocked", "GPU idle: jobs exist but none can run", d("idle_blocked_s"), M, blocked_how)
        # the scheduler's idle with no job, divided by the timeline where the files allow it
        both = startup is not None and tail is not None
        tl = [("idle_all_in_tool", "GPU idle, no job: every live agent waits for a tool", all_tool, "timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step]")]
        if both:
            tl += [("idle_startup", "GPU idle, no job: before the first step", startup, "first_step_unix_ms - time of stats_before.json"),
                   ("idle_teardown", "GPU idle, no job: after the last step (verifier, teardown)", tail, "time of stats_after.json - last_step_unix_ms")]
        else:
            tl += [("idle_outside", "GPU idle, no job: before the first and after the last step", outside, "wall - (last_step - first_step)")]
        tl += [("idle_no_session", "GPU idle, no job: no session alive between steps", none_alive, "timeline: no session between started and ended")]
        nojob = d("idle_no_job_s")
        tl_ok = all(t[2] is not None for t in tl)
        tl_sum = sum(t[2] for t in tl) if tl_ok else None
        if tl_ok and tl_sum <= nojob + 1.0:
            for k, lab, v, how in tl:
                row(k, lab, v, D, how + " (part of idle_no_job_s = %.1f s MEASURED)" % nojob)
            row("idle_no_job_rest", "GPU idle, no job: an agent is alive and not in a tool, yet no job is queued", nojob - tl_sum, D,
                "idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time")
        else:
            if tl_ok:
                note("timeline idle rows (%.1f s) exceed idle_no_job_s (%.1f s): shown as one measured row" % (tl_sum, nojob))
            row("idle_no_job", "GPU idle: no job exists", nojob, M, "idle_no_job_s (timeline files missing or inconsistent: not divided further)")
        row("loop_rest", "scheduler loop time under no counter", wall - busy - d("step_plan_s") - d("post_step_s") - d("cmd_s") - d("idle_s"), D,
            "wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads)")
    if not measured:
      row("decode", "decode", decode_s, E, "busy_s - c*prefill_tokens, c=%s ms/token (%s)%s" % ("%.3f" % (c_used * 1e3) if c_used else "?", rule, err_txt))
      row("prefill_new", "new prefill", new_s, E, "c*prefill_tokens x (1 - ledger share of recomputed tokens)%s" % (" (share %.3f)" % (1 - re_share) if re_share is not None else ""))
      row("prefill_again", "re-prefill after compaction", re_s, E, "c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork%s" % (" (%.3f)" % re_share if re_share is not None else ""))
    if host:
        out["split_sum_s"] = round(sum(r["s"] for r in rows), 1)
        out["split_sum_pct"] = round(100 * sum(r["s"] for r in rows) / wall, 2)
    else:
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
        "tok_s_in_decode_time": val(gen / decode_s if decode_s else None, KD, "decode_tokens / decode time of the split"),
        "decode_ms_per_decode_step": val(1e3 * decode_s / dsteps if decode_s and dsteps else None, KD, "decode time of the split / decode_steps"),
        "tool_wait_per_agent_sum_s": val(tot(led("exec_s")), M, "sum of session exec_s (overlaps other agents' compute; not in the split)"),
        "llm_per_agent_sum_s": val(res("llm_s"), M, "sum of agent llm_s (overlapping)"),
        "rebuild_per_agent_sum_s": val(rebuild_s, M, "sum of agent rebuild_s (overlapping)"),
        "session_queue_sum_s": val(tot(led("queue_s")), M, "sum of ledger queue_s (created -> started)"),
        "mem_waits": val(d("mem_waits"), M, "scheduler mem_waits", 0), "mem_defers": val(d("mem_defers"), M, "scheduler mem_defers", 0),
        "snapshot_hits": val(d("snapshot_hits"), M, "snapshot_hits", 0),
    }
    out["transfers"] = {
        "kv_xfer_wait_s": val(d("kv_xfer_wait_s"), M, "engine timers: thread blocked for a free GPU page + compute stream waiting for a copy to the GPU (inside busy_s)", 3),
        "state_xfer_wait_s": val(d("state_xfer_wait_s"), M, "engine timer, only counted with HOUSHO_STATE_XFER_SYNC=1; asynchronous state waits happen on the GPU and are not timed", 3),
        "xfer_stream_s": val(d("xfer_stream_s"), M, "time the transfer stream spent copying (overlaps computation)", 3),
        "bytes_moved_or_zero": xfer_how}
    out["waits"] = waits(s0, s1)
    out["per_step"] = per_step(d, steps, busy, parts)
    out["attribution"] = {
        "split_source": "scheduler counters" if measured else "model",
        "model_decode_s": None if est_model["decode_s"] is None else round(est_model["decode_s"], 1), "model_rule": est_model["rule"],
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
    hs0, hs1, ht0, ht1 = s0.get("decode_rows_hist_steps"), s1.get("decode_rows_hist_steps"), s0.get("decode_rows_hist_s"), s1.get("decode_rows_hist_s")
    if hs0 and hs1 and ht0 and ht1 and len(hs0) == len(hs1) == len(ht0) == len(ht1):
        names = s1.get("decode_rows_hist_buckets") or ["0", "1", "2-4", "5-8", "9-16", "17-32", "33+"]
        hs, ht = [b - a for a, b in zip(hs0, hs1)], [b - a for a, b in zip(ht0, ht1)]
        ns, nt = sum(hs), sum(ht)
        rows_info["distribution_measured"] = [{"rows": names[i], "steps": hs[i], "s": round(ht[i], 2), "step_share": round(hs[i] / ns, 4) if ns else None,
                                               "time_share": round(ht[i] / nt, 4) if nt else None, "kind": M} for i in range(len(hs))]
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


def per_step(d, steps, busy, parts):
    """Host and GPU time of a scheduler step by part, as totals and per step. Counters are not kept per step kind, so the
    divisor is all steps (prefill-only steps included). Rows marked 'of' are inside the row named, not beside it."""
    if not steps:
        return None
    z = lambda *ks: None if any(d(k) is None for k in ks) else sum(d(k) for k in ks)
    step_host = None if d("step_plan_s") is None or d("post_step_s") is None else busy + d("step_plan_s") + d("post_step_s")
    rows = []
    def r(key, label, v, of, how, n=None, nbytes=None):
        rows.append({"key": key, "label": label, "s": None if v is None else round(v, 4), "ms_per_step": None if v is None else round(1e3 * v / steps, 4),
                     "pct_of_step": None if v is None or not step_host else round(100 * v / step_host, 2), "inside": of, "count": n, "bytes": nbytes,
                     "bytes_per_step": None if nbytes is None else round(nbytes / steps, 1), "kind": M if v is not None or n is not None or nbytes is not None else "MISSING", "how": how})
    r("gpu_compute", "GPU compute (decode call)", busy, None, "busy_s: host time inside Engine::decode, which ends with the step's one blocking readback")
    r("gpu_enqueue", "host launching the step", d("engine_enqueue_s"), "gpu_compute", "engine_enqueue_s (of it preparing uploads %s s)" % fmt(d("engine_host_prep_s"), 3), nbytes=d("h2d_input_bytes"))
    r("gpu_wait", "host waiting for the GPU to finish the step", d("engine_readback_s"), "gpu_compute", "engine_readback_s: the wait in the argmax readback (4 bytes per output row)",
      n=d("argmax_readbacks"), nbytes=d("argmax_readback_bytes"))
    r("xfer_waits", "state / KV transfer waits", z("kv_host_wait_s", "kv_compute_stall_s", "state_sync_wait_s"), "gpu_compute",
      "kv_host_wait_s %s + kv_compute_stall_s %s + state_sync_wait_s %s (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved" % (
          fmt(d("kv_host_wait_s"), 3), fmt(d("kv_compute_stall_s"), 3), fmt(d("state_sync_wait_s"), 3)),
      n=z("state_to_host_count", "state_to_gpu_count"), nbytes=z("state_to_host_bytes", "state_to_gpu_bytes", "kv_to_host_bytes", "kv_to_gpu_bytes"))
    r("graph_capture", "graph capture", d("graph_capture_s"), "gpu_compute", "graph_capture_s (%s captures, %s reuses, %s evictions, %s cached); launches take graph_launch_s %s s" % (
        d("graph_captures"), d("graph_reuses"), d("graph_evictions"), d("graph_cached"), fmt(d("graph_launch_s"), 3)), n=d("graph_captures"))
    r("choice_gpu", "token choice on GPU (host view)", z("choice_argmax_s", "choice_candidates_s"), None,
      "choice_argmax_s %s (%s calls, host array reads) + choice_candidates_s %s (%s calls); rows: greedy %s, candidates %s, whole vocabulary %s, forced %s" % (
          fmt(d("choice_argmax_s"), 4), d("choice_argmax_calls"), fmt(d("choice_candidates_s"), 4), d("choice_candidates_calls"),
          d("choice_greedy_rows"), d("choice_candidate_rows"), d("choice_full_scan_rows"), d("choice_forced_rows")))
    r("readback_cand", "GPU->host: candidates (one copy per sampling step)", d("candidates_readback_s"), "choice_gpu", "candidates_readback_s", n=d("candidates_readbacks"), nbytes=d("candidates_readback_bytes"))
    r("readback_logits", "GPU->host: whole-vocabulary rows (one copy per row)", z("choice_logits_s", "deliver_logits_s"), None,
      "choice_logits_s %s + deliver_logits_s %s as the caller saw them; the copies alone: logits_readback_s %s" % (fmt(d("choice_logits_s"), 4), fmt(d("deliver_logits_s"), 4), fmt(d("logits_readback_s"), 4)),
      n=d("logits_readbacks"), nbytes=d("logits_readback_bytes"))
    r("host_sampling", "host sampling", z("host_sample_s", "deliver_sample_s", "capture_s"), None,
      "host_sample_s %s (candidates or whole vocabulary) + deliver_sample_s %s + capture_s %s (capture_topk: %s rows)" % (
          fmt(d("host_sample_s"), 4), fmt(d("deliver_sample_s"), 4), fmt(d("capture_s"), 4), d("capture_rows")))
    r("cpu_token", "CPU token processing", z("callback_s", "token_process_s", "finish_s"), None,
      "callback_s %s (%s on_token calls: agent budgets) + token_process_s %s (stop conditions, records) + finish_s %s (%s jobs)" % (
          fmt(d("callback_s"), 4), d("callback_calls"), fmt(d("token_process_s"), 4), fmt(d("finish_s"), 4), d("finishes")))
    if parts:
        thr = (d("token_choice_s") or 0.0) - sum(d(k) or 0.0 for k in ("choice_candidates_s", "choice_argmax_s", "choice_logits_s", "host_sample_s"))
        books = sum(d(k) or 0.0 for k in ("post_account_s", "post_history_s", "post_rest_s"))
        r("scheduler", "scheduler (planning, accounts, histories)", d("step_plan_s") + books + max(0.0, thr), None,
          "step_plan_s %s (rotate_s %s, defrag_s %s, of it relocation_s %s) + post_account_s %s + post_history_s %s + post_rest_s %s + rest of token_choice_s %s (thread start and join; 0 when the thread sums exceed the wall time)" % (
              fmt(d("step_plan_s"), 3), fmt(d("rotate_s"), 3), fmt(d("defrag_s"), 3), fmt(d("relocation_s"), 3), fmt(d("post_account_s"), 3), fmt(d("post_history_s"), 3),
              fmt(d("post_rest_s"), 3), fmt(thr, 3)))
    else:                                                         # older server: the two measured host rows, undivided
        r("scheduler", "scheduler: planning a step", d("step_plan_s"), None, "step_plan_s")
        r("post_step", "after the decode call, undivided (token choice, readbacks, callbacks, accounts)", d("post_step_s"), None, "post_step_s (the server exports no parts)")
    return {"steps": steps, "step_host_s": None if step_host is None else round(step_host, 3), "parts_exported": bool(parts), "rows": rows,
            "how": "per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. "
                   "Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the "
                   "thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time."}


def waits(s0, s1):
    """Per-job waits from the scheduler's log-scale histograms (differences of counts; max is of the whole server life)."""
    edges = s1.get("wait_hist_edges_s")
    if not edges:
        return None
    out = {"edges_s": edges, "kind": M, "how": "counts[0] below edges[0], counts[i] in [edges[i-1], edges[i]), last: edges[-1] and more; quantiles are the upper edge of the bucket that holds them"}
    for k, what in (("queue_wait", "submit -> first step that carried the job"), ("park_wait", "one stay without a seat"), ("ttft", "submit -> first generated token")):
        a, b = s0.get(k + "_hist"), s1.get(k + "_hist")
        if not a or not b or len(a) != len(b):
            out[k] = None
            continue
        c = [y - x for x, y in zip(a, b)]
        n = sum(c)
        def q(p):
            acc = 0
            for i, v in enumerate(c):
                acc += v
                if n and acc >= p * n:
                    return edges[i] if i < len(edges) else None      # None: beyond the last edge
            return None
        out[k] = {"what": what, "counts": c, "n": n, "sum_s": round(s1.get(k + "_sum_s", 0) - s0.get(k + "_sum_s", 0), 2),
                  "p50_below_s": q(0.5), "p90_below_s": q(0.9), "p99_below_s": q(0.99), "max_s_server_life": s1.get(k + "_max_s")}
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
    L += ["", "Split source: %s%s." % (a["split_source"], "" if a["split_source"] == "model" else "; the model below is for comparison only (its decode time: %s s)" % fmt(a["model_decode_s"])),
          "", "Attribution (%s): decode time by estimate %s; error +-%s s; rows rule (not used) %s s; c = %s ms per prompt token; telemetry check: %s of samples work without emitting tokens (estimated prefill %s %% of wall)." % (
        a["rule_used"], a["decode_s_by_estimate"], fmt(a["error_s"]), fmt(a["decode_s_rows_rule_not_used"]), fmt(a["c_ms_per_prefill_token_rebuild"], 3),
        fmt(a["telemetry_check_share_of_samples_working_without_tokens"], 3), fmt(a["prefill_share_of_wall_estimated"], 1)), "",
          "Not in the split (overlapping, per agent, MEASURED): tool wait %s s, model calls %s s, rebuilds %s s, session queue %s s. mem_waits %s, mem_defers %s." % (
              fmt(g("tool_wait_per_agent_sum_s")), fmt(g("llm_per_agent_sum_s")), fmt(g("rebuild_per_agent_sum_s")), fmt(g("session_queue_sum_s")), fmt(g("mem_waits"), 0), fmt(g("mem_defers"), 0)), ""]
    r = o["decoding_rows"]
    L.append("Decoding rows per step: %s time-weighted (DERIVED), %s per decode step (DERIVED); %s ms per step; decode alone %s ms per decode step and %s tok/s (%s). Histogram: %s." % (
        fmt(r["mean_time_weighted"]["value"], 2), fmt(r["mean_per_decode_step"]["value"], 2), fmt(g("ms_per_step")), fmt(g("decode_ms_per_decode_step")), fmt(g("tok_s_in_decode_time")),
        t["tok_s_in_decode_time"]["kind"], "below" if r.get("distribution_measured") else "not logged"))
    if r.get("distribution_measured"):
        L += ["", "| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |", "|---|---:|---:|---:|---:|"]
        L += ["| %s | %d | %s | %s | %s |" % (b["rows"], b["steps"], fmt(None if b["step_share"] is None else 100 * b["step_share"]), fmt(b["s"]),
                                           fmt(None if b["time_share"] is None else 100 * b["time_share"])) for b in r["distribution_measured"]]
    w = o.get("waits")
    if w:
        L += ["", "| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for k in ("queue_wait", "park_wait", "ttft"):
            h = w.get(k)
            if h:
                L.append("| %s: %s | %d | %s | %s | %s | %s | %s |" % (k, h["what"], h["n"], fmt(h["sum_s"] / h["n"] if h["n"] else None, 2), fmt(h["p50_below_s"], 2),
                                                                 fmt(h["p90_below_s"], 2), fmt(h["p99_below_s"], 2), fmt(h["max_s_server_life"], 2)))
    x = o.get("transfers")
    if x and x["kv_xfer_wait_s"]["value"] is not None:
        L += ["", "Transfer waits inside busy_s (MEASURED, engine timers): KV %s s, state %s s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy %s s." % (
            fmt(x["kv_xfer_wait_s"]["value"], 2), fmt(x["state_xfer_wait_s"]["value"], 2), fmt(x["xfer_stream_s"]["value"], 2))]
    ps = o.get("per_step")
    if ps:
        L += ["", "Per step (MEASURED, %s steps; %s). %s" % (ps["steps"], "parts exported" if ps["parts_exported"] else "this server exports no parts of post_step_s: fallback rows", ps["how"]), "",
              "| part of a step | total s | ms per step | % of step | count | bytes per step | how |", "|---|---:|---:|---:|---:|---:|---|"]
        for q in ps["rows"]:
            if q["kind"] == "MISSING" and not ps["parts_exported"]:
                continue                                          # older server: only the rows it has counters for
            L.append("| %s%s | %s | %s | %s | %s | %s | %s |" % ("- of it: " if q["inside"] else "", q["label"], fmt(q["s"], 3), fmt(q["ms_per_step"], 4), fmt(q["pct_of_step"], 2),
                                                               "" if q["count"] is None else "%d" % q["count"], "" if q["bytes_per_step"] is None else fmt(q["bytes_per_step"], 0), q["how"]))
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
