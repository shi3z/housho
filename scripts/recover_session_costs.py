#!/usr/bin/env python3
"""Per-trial cost of a Harbor job that ran before the server kept a ledger, from the session files the server wrote
when each session ended (<job>/serve/s<N>/session.json). Those files do not name the trial, so trials and sessions
are paired by order: the harness opens a session when a trial's agent starts, and the server numbers sessions in
the order they are opened. A trial is paired with the session that ran as long as its agent did (within `tol`
seconds); trials that ran equally long are paired in order, and the row says so (column paired_by). If the counts
differ or a trial has no session of its length, nothing is written.

usage: recover_session_costs.py <job dir> [tol seconds, default 15] -> <job dir>/recovered_costs.csv
Reads no verifier output. A value the session file does not have stays empty."""
import csv, glob, json, os, re, sys
from datetime import datetime
job = sys.argv[1].rstrip("/"); tol = float(sys.argv[2]) if len(sys.argv) > 2 else 15
ts = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))
trials = []
for d in glob.glob(os.path.join(job, "harbor", "*__*")):
    try: r = json.load(open(os.path.join(d, "result.json")))
    except Exception: continue
    a = r.get("agent_execution") or {}
    if not a.get("started_at"): continue
    trials.append({"trial": os.path.basename(d), "start": ts(a["started_at"]), "agent_s": (ts(a["finished_at"]) - ts(a["started_at"])).total_seconds(),
                   "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"), "exception": (r.get("exception_info") or {}).get("exception_type")})
trials.sort(key=lambda t: t["start"])
sess = sorted(glob.glob(os.path.join(job, "serve", "s*", "session.json")), key=lambda p: int(re.search(r"/s(\d+)/", p).group(1)))
if len(sess) != len(trials): sys.exit(f"{len(trials)} trials but {len(sess)} session files: not paired")
loaded = [json.load(open(p)) for p in sess]
# Each trial takes the session whose wall time is its agent time (within tol). Where several trials ran equally
# long, they take their candidates in order (trials by agent start, sessions by number) and the row says so: the
# harness opens a session a moment after the agent starts, so order alone is evidence, not proof.
free = list(range(len(loaded))); pairs = []
for t in trials:
    cand = [i for i in free if abs(loaded[i].get("result", {}).get("wall_s", -1e9) - t["agent_s"]) <= tol]
    if not cand: sys.exit(f"{t['trial']} ran {t['agent_s']:.0f} s and no unpaired session ran that long: not paired")
    rivals = [u for u in trials if u is not t and abs(u["agent_s"] - t["agent_s"]) <= 2 * tol]
    pairs.append((t, loaded[cand[0]], "wall time" if not rivals else f"order among {len(rivals) + 1} trials of equal time"))
    free.remove(cand[0])
rows = []
for t, s, how in pairs:
    r = s.get("result", {})
    g = lambda k: r.get(k, "")
    tc = sum(r.get(k) or 0 for k in ("tok_code", "tok_tool", "tok_coord", "tok_mem"))
    rows.append({"task": t["trial"].split("__")[0], "trial": t["trial"], "session": s["id"], "paired_by": how, "reward": t["reward"], "exception": t["exception"] or "",
                 "agent_s": round(t["agent_s"], 1), "session_wall_s": round(r.get("wall_s", 0), 1), "status": g("status"), "turns": g("turns"), "tool_calls": g("tool_calls"),
                 "generated_tokens": g("generated_tokens"), "thinking_tokens": g("think_tokens"), "tool_call_tokens": round(tc, 1), "discarded_tokens": g("tok_discard"),
                 "prompt_tokens": g("lead_prompt_tokens"), "prompt_cached_tokens": g("lead_cached_tokens"), "pf_initial": g("pf_initial"), "pf_tool": g("pf_tool"),
                 "pf_mem": g("pf_mem"), "pf_strip": g("pf_strip"), "pf_fork": g("pf_fork"), "pf_other": g("pf_other"), "compact_evaluated": g("compact_evaluated"),
                 "compactions": g("compactions"), "branch_generated": g("branch_generated"), "probe_tokens": g("probe_tokens"), "llm_s": g("llm_s"), "exec_s": g("exec_s"),
                 "exec_calls": g("exec_calls")})
with open(os.path.join(job, "recovered_costs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(f"{r['task']:28} {r['session']:4} [{r['paired_by']}] reward {r['reward']} {r['status']:10} agent {r['agent_s']:7.0f} s  generated {r['generated_tokens']:>6}  thinking {r['thinking_tokens']:>6}  turns {r['turns']}")
print("generated, all trials:", sum(int(r["generated_tokens"]) for r in rows))
