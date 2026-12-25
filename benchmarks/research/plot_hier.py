#!/usr/bin/env python3
"""Figures of the hierarchical cells (REPRODUCIBLE kind; benchmarks/research/PROTOCOL.md addendum 1).

  plot_hier.py <hier_summary.csv> <output dir>

Every point is a measured cell with the plan given and the official sampling: the line is the mean of the
repetitions, the small dots are the single runs. Nothing is interpolated; a cell that was not run is absent.
research_hier_completion_time.png, research_hier_prompt_rows.png, research_hier_kv_positions.png
"""
import csv, sys, os, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# categorical slots in fixed order (the validated default palette on a light surface, as in plot.py); colour follows the arm
ARMS = [("share_dedup", "flat fork, no area documents (existing arm)", "#257de0", "o"),
        ("flat_area", "flat fork, area documents per worker", "#f47230", "s"),
        ("hier", "hierarchical: area node, leaves forked from it", "#00b894", "^")]
INK, INK2, GRID = "#191919", "#666666", "#e3e3df"


def load(path):
    cells = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["plan"] != "given" or int(r["timed_out"] or 0) or int(r["greedy"] or 0):
            continue
        cells[(r["arm"], int(r["N"]), int(r["areas"]))].append(r)
    return cells


def figure(cells, conds, col, title, ylabel, out, scale=1.0, fmt="%.0f"):
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel("research workers (areas)", color=INK2); ax.set_ylabel(ylabel, color=INK2)
    xs_all = list(range(len(conds)))
    ax.set_xticks(xs_all); ax.set_xticklabels(["%d (%d)" % c for c in conds])
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2); ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for i, (arm, name, colour, marker) in enumerate(ARMS):
        xs = [x for x, c in enumerate(conds) if (arm, c[0], c[1]) in cells]
        if not xs:
            continue
        runs = [[float(r[col]) * scale for r in cells[(arm, conds[x][0], conds[x][1])]] for x in xs]
        ys = [sum(v) / len(v) for v in runs]
        ax.plot(xs, ys, color=colour, marker=marker, markersize=8, linewidth=2, label="%s (runs per point: %s)" % (name, "/".join(sorted({str(len(v)) for v in runs}))), markeredgecolor="white", markeredgewidth=1.2)
        for x, v in zip(xs, runs):
            if len(v) > 1:
                ax.scatter([x] * len(v), v, s=10, color=colour, zorder=3, edgecolors="white", linewidths=0.4)
        ax.annotate(fmt % ys[-1], (xs[-1], ys[-1]), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8, color=INK)
    ax.set_ylim(bottom=0); ax.set_xlim(-0.3, len(conds) - 0.55)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.text(0.01, 0.01, "Fixed fictional corpus on loopback, plan given, official sampling; one A100, each run its own process from <= 68 C. Mean of the runs; dots = single runs.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    cells = load(sys.argv[1]); out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    main_conds = [(8, 2), (16, 4), (32, 4), (64, 8)]
    conds = [c for c in main_conds if any((a[0], c[0], c[1]) in cells for a in ARMS)]
    figure(cells, conds, "wall_s", "Completion time of a research session: flat fork vs hierarchical prefix sharing", "seconds (lead started -> report delivered)", out + "/research_hier_completion_time.png", fmt="%.0f s")
    figure(cells, conds, "prompt_rows_evaluated", "Prompt rows the GPU evaluated", "prompt rows evaluated (thousands)", out + "/research_hier_prompt_rows.png", scale=1e-3, fmt="%.0f K")
    figure(cells, conds, "kv_positions_used_peak", "K/V positions in use at the peak of the session", "K/V positions (thousands)", out + "/research_hier_kv_positions.png", scale=1e-3, fmt="%.0f K")
