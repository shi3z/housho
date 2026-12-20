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
              "branch_generated", "exp_searches", "exp_reads", "exp_shown", "wall_s", "device_energy_j"):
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
json.dump(out, open(os.path.join(job, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
