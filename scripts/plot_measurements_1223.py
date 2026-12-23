#!/usr/bin/env python3
"""Figure for the README: kernel switches end to end (pure decode) and the first run of the thinking-budget sweep."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titlecolor": INK,
})
rows = list(csv.DictReader(open("docs/figures/e2e_switches_run2.csv")))
x = [int(r["batch"]) for r in rows]
base = [(float(r["default_ms_per_step"]) + float(r["default2_ms_per_step"])) / 2 for r in rows]
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.2))
for key, name, col in (("prev", "dense and state-update switches", BLUE), ("all", "all switches", ORANGE), ("all_graph", "all switches + graph replay", AQUA)):
    y = [(float(r[key + "_ms_per_step"]) / base[i] - 1) * 100 for i, r in enumerate(rows)]
    a.plot(x, y, color=col, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2, label=name)
    a.annotate(f"{y[-1]:.1f} %", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
a.axhline(0, color=MUTED, linewidth=1)
a.set_xscale("log", base=2); a.set_xticks(x); a.set_xticklabels([str(v) for v in x]); a.set_xlim(0.85, 46)
a.set_ylim(-28, 2)
a.set_xlabel("sequences decoded together"); a.set_ylabel("step time against the default engine, %")
a.set_title("Kernel switches, pure decode, logits bit-identical", loc="left")
a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=9)

sb = list(csv.DictReader(open("docs/figures/short_budget_run1.csv")))
names = [r["condition"] for r in sb]
solved = [int(r["solved"]) for r in sb]
bars = b.bar(names, solved, width=0.55, color=BLUE)
for r, bar in zip(sb, bars):
    b.annotate(f'{float(r["solved_per_gpu_hour"]):.1f}', (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 5), textcoords="offset points", ha="center", color=INK, fontsize=9)
b.set_ylim(0, 8); b.set_ylabel("tasks solved of 8; label: solved per GPU-hour"); b.grid(axis="x", visible=False)
b.set_xlabel("thinking budget per turn (AG512: adaptive from 512)")
b.set_title("8 development tasks, one run per condition", loc="left")
fig.savefig("docs/figures/measurements_1223.png")
