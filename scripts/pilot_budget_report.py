#!/usr/bin/env python3
"""Share of pilot tasks solved within a time or token budget, from one run without budgets.
usage: pilot_budget_report.py <job dir>
A task counts as solved within a budget if it was solved and its agent had finished by then. A run with that budget
would behave the same up to the cut, so this is the curve one run can give; it is tuning data, not an evaluation."""
import csv, os, sys
rows = list(csv.DictReader(open(os.path.join(sys.argv[1], "trials.csv"))))
n = len(rows)
f = lambda r, k: float(r.get(k) or 0)
print("| Task | Reward | Ended | Agent time (s) | Generated tokens | Turns |\n|---|---|---|---|---|---|")
for r in rows: print(f"| {r['task']} | {r.get('reward')} | {r.get('status') or r.get('exception')} | {f(r,'agent_s'):.0f} | {r.get('generated_tokens') or 'not recorded'} | {r.get('turns')} |")
ok = [r for r in rows if f(r, "reward") >= 1]
print(f"\nSolved without budget: {len(ok)} of {n}\n\n| Time budget (s) | Solved within it |\n|---|---|")
for T in (300, 600, 900, 1200, 1800, 2700, 3600): print(f"| {T} | {sum(f(r,'agent_s') <= T for r in ok)} of {n} |")
print("\n| Generated-token budget | Solved within it |\n|---|---|")
# An agent stopped by the time limit never writes its counters, so its token count is unknown, not zero.
known = [r for r in ok if r.get("generated_tokens")]
for G in (5000, 10000, 20000, 30000, 50000, 80000): print(f"| {G} | {sum(f(r,'generated_tokens') <= G for r in known)} of {n} |")
if len(known) < len(ok): print(f"\n{len(ok) - len(known)} solved task(s) were stopped by the time limit and have no token count; the token table leaves them out, so it is a lower bound.")
