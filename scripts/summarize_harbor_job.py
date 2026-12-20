#!/usr/bin/env python3
"""One row per trial of a Harbor job run with the HOUSHO agent: reward, how the session ended and what it cost.

usage: summarize_harbor_job.py <job dir (contains harbor/)> -> writes <job dir>/trials.csv and summary.json
Hidden-test output (the verifier directory) is not copied anywhere.

Cost columns come from the server's ledger (<job dir>/serve/ledger/<session>.json, joined on the trial id), which
does not depend on the agent or the harness ending in an orderly way. The columns the harness reported itself
(status, turns, ...) are empty for a trial that was stopped by the time limit. An empty cell means "not recorded";
it is never counted as 0: sums are given together with the number of trials they cover.
"""
import csv, glob, json, os, sys
from datetime import datetime

job = sys.argv[1].rstrip("/")
def secs(t):
    try: return (datetime.fromisoformat(t["finished_at"].replace("Z", "+00:00")) - datetime.fromisoformat(t["started_at"].replace("Z", "+00:00"))).total_seconds()
    except Exception: return None
ledger = {}
for f in glob.glob(os.path.join(job, "serve", "ledger", "*.json")):
    try: l = json.load(open(f))
    except Exception: continue
    if l.get("trial_id"): ledger.setdefault(l["trial_id"], []).append(l)
def led_cols(recs):
    """Ledger columns of one trial (a trial that was retried by the harness has several sessions: summed)."""
    if not recs: return {}
    g = lambda l, *ks: (lambda v: v)(__import__("functools").reduce(lambda a, k: a.get(k) if isinstance(a, dict) else None, ks, l))
    def tot(*ks):
        vals = [g(l, *ks) for l in recs]
        return None if any(v is None for v in vals) else round(sum(vals), 1)
    c = {"led_sessions": len(recs), "led_final": all(l.get("final") for l in recs), "led_state": "+".join(str(l.get("status") or l.get("server_end") or l.get("state")) for l in recs),
         "led_generated": tot("generated", "total"), "led_thinking": tot("generated", "thinking"), "led_thinking_in_discarded": tot("generated", "thinking_in_discarded_turns"), "led_answer": tot("generated", "answer"),
         "led_tool_call": tot("generated", "tool_call"), "led_discarded": tot("generated", "discarded"), "led_gen_probe": tot("generated", "probe"),
         "led_gen_fork_plan": tot("generated", "fork_plan"), "led_gen_unclassified": tot("generated", "unclassified"),
         "led_prefill": tot("prefill", "total"), "led_pf_initial": tot("prefill", "initial"),
         "led_pf_new_tool": tot("prefill", "new_information", "tool_output"), "led_pf_new_mem": tot("prefill", "new_information", "memory_lookup"),
         "led_pf_re_compaction": tot("prefill", "recomputed", "compaction_rebuild"), "led_pf_re_strip": tot("prefill", "recomputed", "thinking_strip"),
         "led_pf_re_fork": tot("prefill", "recomputed", "fork"), "led_pf_other": tot("prefill", "other"), "led_pf_probe": tot("prefill", "probe"),
         "led_pf_unclassified": tot("prefill", "unclassified"),
         "led_fork_branches": tot("thought_fork", "branches"), "led_fork_generated": tot("thought_fork", "generated_tokens"), "led_fork_prefill": tot("thought_fork", "prefill_tokens"),
         "led_kv_evictions": tot("kv", "evictions"), "led_kv_restores": tot("kv", "restores"), "led_kv_bytes_to_host": tot("kv", "bytes_to_host"),
         "led_kv_bytes_to_gpu": tot("kv", "bytes_to_gpu"), "led_state_evictions": tot("kv", "state_evictions"), "led_mem_waits": tot("kv", "mem_waits"), "led_mem_defers": tot("kv", "mem_defers"),
         "led_gpu_step_s": tot("gpu", "gpu_step_s"), "led_gpu_row_share_s": tot("gpu", "gpu_row_share_s"), "led_wall_s": tot("wall_s"), "led_queue_s": tot("queue_s"),
         "led_exec_s": tot("exec_s"), "led_turns": tot("counters_through", "turns")}
    return c
LED = ["led_sessions", "led_final", "led_state", "led_generated", "led_thinking", "led_thinking_in_discarded", "led_answer", "led_tool_call", "led_discarded", "led_gen_probe", "led_gen_fork_plan",
       "led_gen_unclassified", "led_prefill", "led_pf_initial", "led_pf_new_tool", "led_pf_new_mem", "led_pf_re_compaction", "led_pf_re_strip", "led_pf_re_fork", "led_pf_other",
       "led_pf_probe", "led_pf_unclassified", "led_fork_branches", "led_fork_generated", "led_fork_prefill", "led_kv_evictions", "led_kv_restores", "led_kv_bytes_to_host",
       "led_kv_bytes_to_gpu", "led_state_evictions", "led_mem_waits", "led_mem_defers", "led_gpu_step_s", "led_gpu_row_share_s", "led_wall_s", "led_queue_s", "led_exec_s", "led_turns"]
# The server writes a session's result and command trace itself when the session ends, also when the harness
# cancelled it at the time limit. A trial whose harness side never wrote agent/housho_session.json gets that file
# from the server's copy (marked as such), so the other reports see what really happened instead of nothing.
server_sessions = {}
for f in glob.glob(os.path.join(job, "serve", "s*", "session.json")):
    try: sj = json.load(open(f))
    except Exception: continue
    t = (sj.get("options") or {}).get("trial_id")
    if t: server_sessions[t] = sj
rows = []
for d in sorted(glob.glob(os.path.join(job, "harbor", "*__*"))):
    row = {"task": os.path.basename(d).split("__")[0], "trial": os.path.basename(d)}
    try: r = json.load(open(os.path.join(d, "result.json")))
    except Exception: r = {}
    row["reward"] = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    row["exception"] = (r.get("exception_info") or {}).get("exception_type")
    row["agent_s"] = secs(r.get("agent_execution") or {})
    hs = os.path.join(d, "agent", "housho_session.json")
    if not os.path.exists(hs) and os.path.basename(d) in server_sessions and os.path.isdir(os.path.dirname(hs)):
        sj = server_sessions[os.path.basename(d)]
        json.dump({"mode": (sj.get("options") or {}).get("condition"), "options": sj.get("options"), "result": sj.get("result"), "trace": sj.get("trace"),
                   "written_by": "scripts/summarize_harbor_job.py from the server's session file: the harness was stopped before it wrote this"}, open(hs, "w"), indent=1)
    try: s = json.load(open(hs))
    except Exception: s = {}
    row["session_file"] = "missing" if not s else ("server" if s.get("written_by") else "harness")
    res = s.get("result", {})
    row["mode"] = s.get("mode")
    for k in ("status", "turns", "tool_calls", "generated_tokens", "tok_discard", "tok_code", "lead_prompt_tokens", "compactions", "rereads", "budget_grows",
              "stalls", "cutoffs", "think_closes", "exec_calls", "thought_forks", "branches", "branches_stopped", "branches_pruned", "branches_restarted",
              "branch_generated", "exp_searches", "exp_reads", "exp_shown", "think_tokens", "think_checkpoints", "think_extends", "think_loops", "answer_extends",
              "reread_chars", "pf_initial", "pf_tool", "pf_mem", "pf_strip", "pf_fork", "pf_other", "compact_evaluated", "compact_reused",
              "think_stripped", "think_strips", "branch_prompt", "branch_state_adopted", "branch_plans", "lead_cached_tokens", "llm_s", "exec_s", "wall_s", "device_energy_j"):
        v = res.get(k)
        row[k] = round(v, 1) if isinstance(v, float) else (json.dumps(v) if isinstance(v, list) else v)
    lc = led_cols(ledger.get(row["trial"]))
    for k in LED: row[k] = lc.get(k)
    rows.append(row)
if rows:
    with open(os.path.join(job, "trials.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
n = len(rows); solved = sum(1 for r in rows if (r["reward"] or 0) >= 1)
# Generated tokens of a trial: the ledger's count when there is one, else what the harness reported, else unknown.
def gen_of(r):
    v = r.get("led_generated")
    if v is None: v = r.get("generated_tokens")
    return None if v in (None, "") else float(v)
known = [gen_of(r) for r in rows if gen_of(r) is not None]
gen = int(sum(known))
tel = {}
try: tel = json.load(open(os.path.join(job, "telemetry_summary.json")))
except Exception: pass
gpu_h = tel.get("duration_s", 0) * tel.get("busy_share", 0) / 3600 if tel else None
out = {"job": os.path.basename(job), "trials": n, "solved": solved, "errors": sum(1 for r in rows if r["exception"]),
       "generated_tokens": gen, "generated_tokens_trials_counted": len(known), "generated_tokens_trials_unknown": n - len(known),
       "generated_tokens_source": "ledger" if ledger else "harness (trials stopped by the time limit are unknown)", "discarded_tokens": sum(float(r["tok_discard"] or 0) for r in rows),
       "ended_by_output_limit": sum(1 for r in rows if "output limit" in str(r["status"]) or "token limit" in str(r["status"])),
       "gpu_busy_hours": round(gpu_h, 3) if gpu_h else None, "solved_per_gpu_hour": round(solved / gpu_h, 3) if gpu_h else None,
       "vram_process_mib_max": tel.get("vram_process_mib_max"), "energy_wh": tel.get("energy_wh"),
       "by_task": {r["task"]: r["reward"] for r in rows}}
# Useful throughput: what the GPU's time went into (server counters over the job) and what of it was kept.
def load(n):
    try: return json.load(open(os.path.join(job, n)))
    except Exception: return {}
b, a = load("stats_before.json"), load("stats_after.json")
if a:
    d = lambda k: (a.get(k) or 0) - (b.get(k) or 0)
    up, busy, dec, pre = d("uptime_s"), d("busy_s"), d("decode_tokens"), d("prefill_tokens")
    disc = out["discarded_tokens"]
    reread_tok = sum(float(r.get("reread_chars") or 0) for r in rows) / 3.6
    out["useful_throughput"] = {
        "wall_s": round(up, 1), "gpu_busy_s": round(busy, 1), "gpu_idle_share": round(1 - busy / up, 3) if up else None,
        "generated_tokens": dec, "prefill_tokens": pre, "prefill_per_generated": round(pre / dec, 2) if dec else None,
        "total_tok_s_wall": round(dec / up, 1) if up else None, "total_tok_s_busy": round(dec / busy, 1) if busy else None,
        "effective_tok_s_wall": round((dec - disc) / up, 1) if up else None,
        "discarded_share": round(disc / dec, 3) if dec else None,
        "reread_tokens_est": round(reread_tok), "reread_share_of_prefill": round(reread_tok / pre, 3) if pre else None,
        "mean_active_batch": round(d("batch_time_s") / busy, 2) if busy else None,
        "ms_per_step": round(1000 * busy / d("steps"), 1) if d("steps") else None,
        "tool_wait_s_sum": round(sum(float(r.get("exec_s") or 0) for r in rows), 1),
        "llm_s_sum": round(sum(float(r.get("llm_s") or 0) for r in rows), 1),
        "prefill_by_kind": {"new: initial": sum(int(r.get("pf_initial") or 0) for r in rows), "new: tool output": sum(int(r.get("pf_tool") or 0) for r in rows),
                            "new: memory and experience results": sum(int(r.get("pf_mem") or 0) for r in rows),
                            "again: compaction rebuild": sum(int(r.get("compact_evaluated") or 0) for r in rows),
                            "again: answer after dropping deliberation": sum(int(r.get("pf_strip") or 0) for r in rows),
                            "again: thought fork": sum(int(r.get("pf_fork") or 0) for r in rows), "other (turn markers, notices)": sum(int(r.get("pf_other") or 0) for r in rows),
                            "reused from snapshots (not evaluated)": sum(int(r.get("lead_cached_tokens") or 0) for r in rows)},
        "solved_per_gpu_busy_hour": round(solved / (busy / 3600), 3) if busy else None,
        "generated_tokens_per_solved": round(dec / solved) if solved else None}
if ledger:
    def lsum(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return {"sum": round(sum(v), 1), "trials_counted": len(v), "trials_unknown": n - len(v)}
    out["ledger"] = {k[4:]: lsum(k) for k in LED if k not in ("led_final", "led_state", "led_sessions")}
    out["ledger"]["records_not_final"] = sum(1 for r in rows if r.get("led_final") is False)
    out["ledger"]["trials_without_record"] = sum(1 for r in rows if r.get("led_sessions") is None)
json.dump(out, open(os.path.join(job, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
