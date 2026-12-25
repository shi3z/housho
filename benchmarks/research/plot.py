#!/usr/bin/env python3
"""Figures of the Parallel Web Research benchmark (REPRODUCIBLE kind only; benchmarks/research/PROTOCOL.md).

  plot.py <summary.csv> <output dir>

summary.csv has the columns of score.py. Every point is a measured cell; repetitions of a cell are drawn as their
mean with the single runs as small dots. Nothing is interpolated or estimated in these figures: a cell that was not
run is absent. Three PNG files: completion time by parallelism per arm; evaluated vs submitted vs logical prompt
rows; HTTP requests that reached the corpus server.
"""
import csv, sys, os, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# categorical slots in fixed order (validated default palette, light surface); colour follows the arm, never its rank
ARMS = [("seq", "(a) single agent, sequential", "#257de0", "o"),
        ("indep", "(b) independent parallel", "#f47230", "s"),
        ("share", "(c) parallel + K/V sharing (fork)", "#00b894", "^"),
        ("share_dedup", "(d) K/V sharing + web dedup", "#f2a600", "D"),
        ("auto_dedup", "(d') automatic prefix + web dedup", "#ee7fac", "v")]
INK, INK2, GRID = "#191919", "#666666", "#e3e3df"


def load(path):
    cells = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["plan"] != "given" or int(r["timed_out"] or 0):
            continue
        cells[(r["arm"], int(r["N"]))].append(r)
    return cells


def axes(title, xlabel, ylabel, ns):
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=INK2); ax.set_ylabel(ylabel, color=INK2)
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2); ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    return fig, ax


def series(ax, cells, col, ns, scale=1.0, label_last=True, fmt="%.0f"):
    # arms whose values coincide are drawn one over the other: earlier arms get the wider line, so both stay visible
    for i, (arm, name, colour, marker) in enumerate(ARMS):
        xs = [n for n in ns if (arm, n) in cells]
        if not xs:
            continue
        ys = [sum(float(r[col]) for r in cells[(arm, n)]) / len(cells[(arm, n)]) * scale for n in xs]
        ax.plot(xs, ys, color=colour, marker=marker, markersize=9 - i, linewidth=[5.0, 4.0, 3.0, 2.0, 1.2][i], label=name, markeredgecolor="white", markeredgewidth=1.2)
        for n in xs:
            if len(cells[(arm, n)]) > 1:
                ax.scatter([n] * len(cells[(arm, n)]), [float(r[col]) * scale for r in cells[(arm, n)]], s=9, color=colour, zorder=3)
        if label_last:
            ax.annotate(fmt % ys[-1], (xs[-1], ys[-1]), textcoords="offset points", xytext=(7, 0), va="center", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")


def main():
    cells = load(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    ns = sorted({n for _, n in cells})
    reps = "; ".join("%s N=%d: %d runs" % (a, n, len(v)) for (a, n), v in sorted(cells.items()) if len(v) > 1) or "one run per cell"
    note = "Measured on one A100 80 GB, Muse Glimmer 1.5 30B Q4_K, official sampling, fixed corpus on loopback with simulated latency.\n%s. A missing point is a cell that was not run." % reps

    fig, ax = axes("Completion time of a research session (lead start to final report)", "research agents (N questions)", "seconds", ns)
    series(ax, cells, "wall_s", ns)
    ax.set_ylim(bottom=0); fig.text(0.01, 0.01, note, fontsize=7, color=INK2, va="bottom"); fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "research_completion_time.png")); plt.close(fig)

    # prompt rows: three panels sharing one y axis (one measure, one scale), one per quantity
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.8), dpi=150, sharey=True)
    for ax, (col, title) in zip(axs, [("logical_prompt_tokens", "logical (what independent contexts hold)"), ("prompt_tokens_submitted", "submitted to the scheduler"), ("prompt_rows_evaluated", "evaluated on the GPU")]):
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2); ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.set_xlabel("research agents", color=INK2)
        series(ax, cells, col, ns, scale=1e-3, fmt="%.0fk")
        if ax is not axs[0]: ax.get_legend().remove()
    axs[0].set_ylabel("prompt rows (thousands of tokens)", color=INK2); axs[0].set_ylim(bottom=0)
    fig.suptitle("Prompt rows per research session: logical, submitted, evaluated", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, note, fontsize=7, color=INK2, va="bottom"); fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(out, "research_prefill_rows.png")); plt.close(fig)

    fig, ax = axes("HTTP requests that reached the corpus server (robots.txt included)", "research agents (N questions)", "requests per session", ns)
    series(ax, cells, "http_server", ns)
    ax.set_ylim(bottom=0); fig.text(0.01, 0.01, note, fontsize=7, color=INK2, va="bottom"); fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "research_http_requests.png")); plt.close(fig)
    print("figures in", out)


if __name__ == "__main__":
    main()
