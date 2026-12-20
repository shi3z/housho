#!/usr/bin/env python3
"""Solved share against compute, per condition: one panel by generated tokens per task, one by wall time per task.

usage: scaling_curve.py <out prefix> <label=job dir> [...]
A task counts as solved within a budget if it was solved and its agent had ended by then (tokens include thought-fork
branches that were not adopted and productivity probes: the session's total). Writes <prefix>.csv and <prefix>.png.
Curves from runs without budgets are what one run can say about smaller budgets; they are not separate evaluations."""
import csv, json, glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.exit("scaling_curve.py is withdrawn: it counted a task as solved within a budget from the final result of a run without that budget. "
         "Success at a budget is reported only from runs stopped at that budget and scored (think_sweep.sh, BASE_OPTIONS token_budget / time_budget_s).")
prefix = sys.argv[1]
INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
COLORS = ["#2a78d6", "#d9772b", "#2e9d6b", "#8a5bd6", "#c2415d", "#5a6b7d", "#b08900", "#178a9e"]   # fixed order, by condition as given
rows, series = [], []
for a in sys.argv[2:]:
    label, d = a.split("=", 1)
    pts = []; unknown = 0; ledgers = {}
    for lf in glob.glob(os.path.join(d, "serve", "ledger", "*.json")):
        try: l = json.load(open(lf))
        except Exception: continue
        if l.get("trial_id"): ledgers[l["trial_id"]] = l
    for p in sorted(glob.glob(os.path.join(d, "harbor", "*__*", "result.json"))):
        task = os.path.basename(os.path.dirname(p)).split("__")[0]
        rew = ((json.load(open(p)).get("verifier_result") or {}).get("rewards") or {}).get("reward") or 0
        sp = os.path.join(os.path.dirname(p), "agent", "housho_session.json")
        r = json.load(open(sp)).get("result", {}) if os.path.exists(sp) else {}
        # the server ledger's totals when the job has them (they do not depend on how the session ended); a trial
        # without any record has unknown cost: it stays in the denominator and never counts as solved within a budget
        led = ledgers.get(os.path.basename(os.path.dirname(p)))
        tok = led["generated"]["total"] if led and led.get("generated") else r.get("generated_tokens")
        wall = led["wall_s"] if led and led.get("wall_s") is not None else r.get("wall_s")
        tok, wall = (None if tok is None else float(tok)), (None if wall is None else float(wall))
        unknown += tok is None or wall is None
        pts.append((task, rew >= 1, tok, wall))
        rows.append({"condition": label, "task": task, "solved": int(rew >= 1), "generated_tokens_total": None if tok is None else int(tok), "wall_s": None if wall is None else round(wall, 1), "cost_source": "ledger" if led else ("session file" if r else "unknown"),
                     "think_tokens": r.get("think_tokens"), "branch_generated": r.get("branch_generated"), "probe_tokens": r.get("probe_tokens"), "status": r.get("status")})
    if unknown: print(f"{label}: {unknown} trial(s) without a cost record; they count as not solved within any budget")
    series.append((label, pts))
with open(prefix + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
for ax, idx, xl in ((axes[0], 2, "Generated tokens per task (thousands, all branches and probes)"), (axes[1], 3, "Wall time per task (minutes)")):
    scale = 1000.0 if idx == 2 else 60.0
    for k, (label, pts) in enumerate(series):
        n = len(pts) or 1
        xs = sorted(p[idx] / scale for p in pts if p[1] and p[idx] is not None)
        xmax = max((p[idx] / scale for p in pts if p[idx] is not None), default=1)
        X, Y = [0.0], [0.0]
        for i, x in enumerate(xs): X += [x, x]; Y += [i / n, (i + 1) / n]
        X.append(xmax); Y.append(len(xs) / n)
        ax.plot(X, [100 * y for y in Y], color=COLORS[k % len(COLORS)], linewidth=2, label=f"{label} ({len(xs)}/{len(pts)})")
    ax.set_xlabel(xl, color=INK, fontsize=9); ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
axes[0].set_ylabel("Tasks solved within that much compute (%)", color=INK, fontsize=9); axes[0].set_ylim(0, 100)
axes[1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig(prefix + ".png", bbox_inches="tight")
print(prefix + ".png", len(rows), "rows")
