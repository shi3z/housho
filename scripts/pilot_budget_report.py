#!/usr/bin/env python3
"""What each task of one run consumed, and how the run ended.
usage: pilot_budget_report.py <job dir>
No success rate at a smaller budget is derived here. A run is not reproducible command for command, and a workspace
that passed at the end says nothing about the workspace at an earlier token count, so success at a budget is only
reported from runs that were stopped at that budget and scored (think_sweep.sh with BASE_OPTIONS token_budget /
time_budget_s). An earlier version of this script printed such tables from final results; they were withdrawn."""
import csv, os, sys
rows = list(csv.DictReader(open(os.path.join(sys.argv[1], "trials.csv"))))
n = len(rows)
f = lambda r, k: float(r.get(k) or 0)
def tok(r):
    """Generated tokens of the trial: the server ledger's count, else the harness's, else None (unknown, not 0)."""
    for k in ("led_generated", "generated_tokens"):
        if r.get(k) not in (None, ""): return float(r[k])
    return None
print("| Task | Reward | Ended | Agent time (s) | Generated tokens | Turns |\n|---|---|---|---|---|---|")
for r in rows: print(f"| {r['task']} | {r.get('reward')} | {r.get('status') or r.get('exception')} | {f(r,'agent_s'):.0f} | {tok(r) if tok(r) is not None else 'not recorded'} | {r.get('turns')} |")
ok = [r for r in rows if f(r, "reward") >= 1]
print(f"\nSolved in this run, with the limits it had: {len(ok)} of {n}")
print("\nSolved tasks, consumption when the run ended (not a success rate at that budget):\n\n| Task | Agent time (s) | Generated tokens, all branches |\n|---|---|---|")
for r in ok: print(f"| {r['task']} | {f(r,'agent_s'):.0f} | {tok(r) if tok(r) is not None else 'not recorded'} |")
