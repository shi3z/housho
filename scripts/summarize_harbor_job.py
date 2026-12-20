#!/usr/bin/env python3
"""One row per trial of a Harbor job run with the HOUSHO agent: reward, how the session ended and what it cost.

usage: summarize_harbor_job.py <job dir (contains harbor/)> -> writes <job dir>/trials.csv and summary.json
Hidden-test output (the verifier directory) is not copied anywhere.
"""
import csv, glob, json, os, sys
from datetime import datetime

job = sys.argv[1].rstrip("/")
def secs(t):
    try: return (datetime.fromisoformat(t["finished_at"].replace("Z", "+00:00")) - datetime.fromisoformat(t["started_at"].replace("Z", "+00:00"))).total_seconds()
    except Exception: return None
rows = []
for d in sorted(glob.glob(os.path.join(job, "harbor", "*__*"))):
    row = {"task": os.path.basename(d).split("__")[0], "trial": os.path.basename(d)}
    try: r = json.load(open(os.path.join(d, "result.json")))
    except Exception: r = {}
    row["reward"] = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    row["exception"] = (r.get("exception_info") or {}).get("exception_type")
    row["agent_s"] = secs(r.get("agent_execution") or {})
    try: s = json.load(open(os.path.join(d, "agent", "housho_session.json")))
    except Exception: s = {}
    res = s.get("result", {})
    row["mode"] = s.get("mode")
    for k in ("status", "turns", "tool_calls", "generated_tokens", "tok_discard", "tok_code", "lead_prompt_tokens", "compactions", "rereads", "budget_grows",
              "stalls", "cutoffs", "think_closes", "exec_calls", "thought_forks", "branches", "branches_stopped", "branches_pruned", "branches_restarted",
              "branch_generated", "exp_searches", "exp_reads", "exp_shown", "think_tokens", "think_checkpoints", "think_extends", "think_loops", "answer_extends",
              "reread_chars", "pf_initial", "pf_tool", "pf_mem", "pf_strip", "pf_fork", "pf_other", "compact_evaluated", "compact_reused",
              "think_stripped", "think_strips", "branch_prompt", "branch_state_adopted", "branch_plans", "lead_cached_tokens", "llm_s", "exec_s", "wall_s", "device_energy_j"):
        v = res.get(k)
        row[k] = round(v, 1) if isinstance(v, float) else (json.dumps(v) if isinstance(v, list) else v)
    rows.append(row)
if rows:
    with open(os.path.join(job, "trials.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
n = len(rows); solved = sum(1 for r in rows if (r["reward"] or 0) >= 1)
gen = sum(int(r["generated_tokens"] or 0) for r in rows)
tel = {}
try: tel = json.load(open(os.path.join(job, "telemetry_summary.json")))
except Exception: pass
gpu_h = tel.get("duration_s", 0) * tel.get("busy_share", 0) / 3600 if tel else None
out = {"job": os.path.basename(job), "trials": n, "solved": solved, "errors": sum(1 for r in rows if r["exception"]),
       "generated_tokens": gen, "discarded_tokens": sum(float(r["tok_discard"] or 0) for r in rows),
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
json.dump(out, open(os.path.join(job, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
