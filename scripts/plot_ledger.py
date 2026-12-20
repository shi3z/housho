#!/usr/bin/env python3
"""Per task: what the generated tokens and the evaluated prompt tokens were, from the server ledger.

usage: plot_ledger.py <out prefix> <job dir> [title]
Reads <job>/trials.csv (scripts/summarize_harbor_job.py; ledger columns) or, for a job that ran before the ledger
existed, <job>/recovered_costs.csv (scripts/recover_session_costs.py). Writes <prefix>.png and <prefix>.csv.
A task without a record is drawn as a hatched "not recorded" label, never as an empty bar."""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
prefix, job = sys.argv[1], sys.argv[2].rstrip("/"); title = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(job)
INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
C = {"thinking": "#2a78d6", "answer": "#d9772b", "tool call": "#2e9d6b", "discarded": "#c2415d", "probe": "#8a5bd6", "fork plan": "#178a9e", "unclassified": "#5a6b7d",
     "initial": "#2a78d6", "new: tool output": "#2e9d6b", "new: memory lookup": "#178a9e", "again: compaction": "#d9772b", "again: thinking strip": "#b08900",
     "again: fork": "#8a5bd6", "other": "#5a6b7d", "answer and other": "#d9772b"}
f = lambda r, k: None if r.get(k) in (None, "") else float(r[k])
rows = []
tp = os.path.join(job, "trials.csv")
if os.path.exists(tp) and any(r.get("led_generated") not in (None, "") for r in csv.DictReader(open(tp))):
    for r in csv.DictReader(open(os.path.join(job, "trials.csv"))):
        th, thd = f(r, "led_thinking"), f(r, "led_thinking_in_discarded") or 0   # discarded turns hold their thinking: not twice
        g = {"thinking": th - thd if th is not None else None, "answer": f(r, "led_answer"), "tool call": f(r, "led_tool_call"), "discarded": f(r, "led_discarded"),
             "probe": f(r, "led_gen_probe"), "fork plan": f(r, "led_gen_fork_plan"), "unclassified": max(0.0, f(r, "led_gen_unclassified") or 0.0)}
        p = {"initial": f(r, "led_pf_initial"), "new: tool output": f(r, "led_pf_new_tool"), "new: memory lookup": f(r, "led_pf_new_mem"),
             "again: compaction": f(r, "led_pf_re_compaction"), "again: thinking strip": f(r, "led_pf_re_strip"), "again: fork": f(r, "led_pf_re_fork"),
             "other": (f(r, "led_pf_other") or 0) + (f(r, "led_pf_unclassified") or 0) + (f(r, "led_pf_probe") or 0) if f(r, "led_prefill") is not None else None}
        rows.append((r["task"], r.get("reward"), g if f(r, "led_generated") is not None else None, p if f(r, "led_prefill") is not None else None))
else:
    for r in csv.DictReader(open(os.path.join(job, "recovered_costs.csv"))):
        gen, th, tc, dc = f(r, "generated_tokens"), f(r, "thinking_tokens"), f(r, "tool_call_tokens"), f(r, "discarded_tokens")
        # these files do not say how much of the thinking lay in discarded turns, so "discarded" cannot be drawn
        # beside "thinking" without counting tokens twice; it is left out here (it is in the CSV of the job)
        g = None if gen is None else {"thinking": min(th, gen), "tool call": min(tc, max(0.0, gen - th)), "answer and other": max(0.0, gen - th - tc)}
        p = {"initial": f(r, "pf_initial"), "new: tool output": f(r, "pf_tool"), "new: memory lookup": f(r, "pf_mem"), "again: compaction": f(r, "compact_evaluated"),
             "again: thinking strip": f(r, "pf_strip"), "again: fork": f(r, "pf_fork"), "other": f(r, "pf_other")}
        rows.append((r["task"], r.get("reward"), g, p))
rows.sort(key=lambda x: x[0])
out = []
fig, axes = plt.subplots(1, 2, figsize=(12, 0.46 * len(rows) + 1.9), dpi=150, sharey=True)
for ax, idx, xl in ((axes[0], 2, "Generated tokens (thousands)"), (axes[1], 3, "Prompt tokens evaluated (thousands)")):
    seen = []
    for i, row in enumerate(rows):
        parts = row[idx]
        if parts is None:
            ax.text(0, i, " not recorded", va="center", ha="left", fontsize=8, color=MUTED, style="italic")
            continue
        x = 0.0
        for k, v in parts.items():
            if not v or v <= 0: continue
            ax.barh(i, v / 1000, left=x, height=0.62, color=C[k], edgecolor="white", linewidth=1.2, label=None if k in seen else k)
            seen.append(k); x += v / 1000
            out.append({"task": row[0], "reward": row[1], "panel": "generated" if idx == 2 else "prefill", "class": k, "tokens": round(v, 1)})
        ax.text(x, i, f" {x:.1f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_xlabel(xl, color=INK, fontsize=9); ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.16 - 0.5 / max(4, len(rows))), ncol=3)
    ax.margins(x=0.12)
axes[0].set_yticks(range(len(rows)))
axes[0].set_yticklabels([f"{t}  ({'solved' if str(rw) not in ('', 'None') and float(rw) >= 1 else 'not solved'})" for t, rw, _, _ in rows], fontsize=8, color=INK)
axes[0].invert_yaxis()
fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(prefix + ".png", bbox_inches="tight")
with open(prefix + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["task", "reward", "panel", "class", "tokens"]); w.writeheader(); w.writerows(out)
print(prefix + ".png", len(out), "rows")
