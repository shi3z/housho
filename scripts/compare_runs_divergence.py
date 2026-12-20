#!/usr/bin/env python3
"""Where two runs of the same tasks stop issuing the same commands.

usage: compare_runs_divergence.py <job dir A> <job dir B> > table.md   (also writes <B>/divergence_vs_<name of A>.csv)
Per task: the number of leading commands that are textually identical in both runs, the time in run B at which the
last identical command started, and each run's reward. Sessions are named by the server-side ledger where it
exists, otherwise by recovered_costs.csv. Reads the agents' command histories and trials.csv only."""
import csv, glob, json, os, sys
def load(job):
    lab, rew = {}, {}
    try:
        for r in csv.DictReader(open(os.path.join(job, "recovered_costs.csv"))): lab[r["session"]] = r["task"]
    except Exception: pass
    for p in glob.glob(os.path.join(job, "serve", "ledger", "s*.json")):
        try:
            l = json.load(open(p))
            if l.get("task_id"): lab[l["session_id"]] = l["task_id"]
        except Exception: pass
    try:
        for r in csv.DictReader(open(os.path.join(job, "trials.csv"))): rew[r["task"]] = r.get("reward", "")
    except Exception: pass
    tr = {}
    for p in glob.glob(os.path.join(job, "serve", "s*", "session.json")):
        s = json.load(open(p))
        if s["id"] in lab: tr[lab[s["id"]]] = s.get("trace", [])
    return tr, rew
A, B = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
(ta, ra), (tb, rb) = load(A), load(B)
rows = []
for t in sorted(set(ta) | set(tb)):
    a, b = ta.get(t), tb.get(t)
    if a is None or b is None:
        rows.append({"task": t, "commands_a": len(a) if a is not None else "", "commands_b": len(b) if b is not None else "", "identical_leading_commands": "",
                     "last_identical_started_s_in_b": "", "reward_a": ra.get(t, ""), "reward_b": rb.get(t, "")}); continue
    n = 0
    while n < min(len(a), len(b)) and a[n]["command"] == b[n]["command"]: n += 1
    rows.append({"task": t, "commands_a": len(a), "commands_b": len(b), "identical_leading_commands": n,
                 "last_identical_started_s_in_b": round(b[n - 1]["t"]) if n else "", "reward_a": ra.get(t, ""), "reward_b": rb.get(t, "")})
out = os.path.join(B, "divergence_vs_" + os.path.basename(os.path.dirname(A)) + "_" + os.path.basename(A) + ".csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("| Task | Commands (A) | Commands (B) | Identical leading commands | Last identical one started at (s, B) | Reward A | Reward B |\n|---|---|---|---|---|---|---|")
for r in rows: print("| " + " | ".join(str(r[k]) for k in r) + " |")
