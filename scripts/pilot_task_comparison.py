#!/usr/bin/env python3
"""Per-task comparison of the pilot runs of one results directory (read-only; uses trials.csv and failure_analysis.csv).

usage: pilot_task_comparison.py <results dir> [out.md]
Tables: solved count per task over all runs; the baseline repeats (pilot_D_*) task by task; every run's totals of
tool use, code changes, checks and time to the first write. One run per condition unless repeated: differences
between single runs are descriptions, not rankings.
"""
import csv, glob, os, sys, statistics as st

root = sys.argv[1]
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
def load(job, name):
    p = os.path.join(root, job, name)
    return {r["task"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
jobs = sorted(j for j in os.listdir(root) if os.path.exists(os.path.join(root, j, "trials.csv")))
T = {j: load(j, "trials.csv") for j in jobs}
F = {j: load(j, "failure_analysis.csv") for j in jobs}
tasks = sorted({t for j in jobs for t in T[j]})
short = lambda j: j.replace("pilot_think_", "").replace("pilot_", "")
out = []
def table(head, rows):
    out.append("| " + " | ".join(head) + " |"); out.append("|" + "---|" * len(head))
    for r in rows: out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    out.append("")
fmt = lambda v, d=0: None if v is None else (f"{v:,.{d}f}")
def cell(j, t, col, src=None, d=0):
    r = (src or T)[j].get(t); return fmt(num(r.get(col)) if r else None, d)

out.append(f"# Pilot runs task by task ({root})\n")
out.append("Runs: " + ", ".join(short(j) for j in jobs) + ". One run each unless the name repeats (D_1, D_2, D_3: the same condition).\n")
out.append("## Solved (1) or not (0), per task and run\n")
rows = []
for t in tasks:
    v = [num(T[j][t]["reward"]) if t in T[j] else None for j in jobs]
    k = [x for x in v if x is not None]
    rows.append([t] + [None if x is None else int(x) for x in v] + [f"{int(sum(k))}/{len(k)}"])
rows.append(["**solved**"] + [int(sum(num(r["reward"]) or 0 for r in T[j].values())) for j in jobs] + [""])
table(["task"] + [short(j) for j in jobs] + ["runs solved"], rows)

D = [j for j in jobs if short(j).startswith("D_")]
if D:
    out.append("## Baseline repeats, task by task\n")
    out.append("Per run, in the order " + ", ".join(short(j) for j in D) + ". Thinking share = thinking tokens / generated tokens. "
               "Rebuild = prompt tokens evaluated again after compactions (`compact_evaluated`).\n")
    rows = []
    for t in tasks:
        g = lambda col, d=0, src=None: " / ".join(cell(j, t, col, src, d) or "–" for j in D)
        share = " / ".join((lambda r: "–" if not r or not num(r["generated_tokens"]) else f"{(num(r['think_tokens']) or 0) / num(r['generated_tokens']):.2f}")(T[j].get(t)) for j in D)
        rows.append([t, " / ".join(str(int(num(T[j][t]["reward"]))) if t in T[j] else "–" for j in D), g("generated_tokens"), g("agent_s"), share, g("compact_evaluated"), g("compactions"), g("stalls")])
    table(["task", "solved", "generated tokens", "agent time (s)", "thinking share", "rebuild prompt tokens", "compactions", "stalls"], rows)
    rows = []
    for col, name in (("generated_tokens", "generated tokens"), ("compact_evaluated", "rebuild prompt tokens"), ("think_tokens", "thinking tokens"), ("tool_calls", "tool calls")):
        tot = [sum(num(r.get(col)) or 0 for r in T[j].values()) for j in D]
        rows.append([name] + [fmt(x) for x in tot] + [fmt(max(tot) - min(tot))])
    rows.append(["solved"] + [int(sum(num(r["reward"]) or 0 for r in T[j].values())) for j in D] + [""])
    table(["total over 8 tasks"] + [short(j) for j in D] + ["range"], rows)

out.append("## Activity per run (sum or median over the 8 tasks)\n")
out.append("Commands, writes and checks are counted from the commands the agent ran (`failure_analysis.csv`): a write is a command that "
           "creates or changes a file, a check is a command that runs a test or the program. First write / first check: seconds from "
           "the start of the task, median over the tasks that had one.\n")
rows = []
for j in jobs:
    tr, fa = T[j], F[j]
    s = lambda src, col: sum(num(r.get(col)) or 0 for r in src.values())
    med = lambda col: (lambda v: fmt(st.median(v)) if v else None)([num(r.get(col)) for r in fa.values() if num(r.get(col)) is not None])
    gen = s(tr, "generated_tokens")
    rows.append([short(j), int(s(tr, "reward")), fmt(gen), f"{s(tr, 'think_tokens') / gen:.2f}" if gen else None, fmt(s(tr, "turns")), fmt(s(tr, "tool_calls")),
                 fmt(s(fa, "commands")), fmt(s(fa, "write_commands")), fmt(s(fa, "check_commands")), sum(1 for r in fa.values() if num(r.get("wrote_code"))),
                 sum(1 for r in fa.values() if num(r.get("ran_own_checks"))), med("first_write_s"), med("first_check_s"), fmt(s(tr, "compact_evaluated")), fmt(s(tr, "compactions"))])
table(["run", "solved", "generated", "thinking share", "turns", "tool calls", "commands", "write commands", "check commands", "tasks with a write", "tasks with own checks",
       "first write (s, median)", "first check (s, median)", "rebuild prompt tokens", "compactions"], rows)

for name in ("T512",):
    j = next((x for x in jobs if short(x) == name), None)
    if not j or not D: continue
    out.append(f"## {name} against the baseline repeats, task by task\n")
    out.append(f"Each cell: {name} vs " + " / ".join(short(d) for d in D) + ".\n")
    rows = []
    for t in tasks:
        c = lambda col, src, d=0: f"{cell(j, t, col, src, d) or '–'} vs " + " / ".join(cell(x, t, col, src, d) or "–" for x in D)
        rows.append([t, c("reward", T), c("turns", T), c("generated_tokens", T), c("commands", F), c("write_commands", F), c("check_commands", F), c("first_write_s", F), c("first_check_s", F)])
    table(["task", "solved", "turns", "generated tokens", "commands", "write commands", "check commands", "first write (s)", "first check (s)"], rows)
text = "\n".join(out)
if len(sys.argv) > 2: open(sys.argv[2], "w").write(text + "\n")
print(text)
