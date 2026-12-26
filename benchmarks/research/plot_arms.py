#!/usr/bin/env python3
"""Bar figures of one condition, one bar per arm (REPRODUCIBLE kind; PROTOCOL.md addenda 2 and 3).

  plot_arms.py auto <csv ...> <out.png>     flat fork / explicit hierarchy / automatic, N=16, 4 areas
  plot_arms.py dyn  <csv ...> <out.png>     specialists read privately / forked from the scout, N=16, 4 groups

Input: per-slot CSV files of score.py. A bar is the mean of the repetitions, the dots are the single runs, the
number is the mean. One panel per quantity (each has its own unit; no second axis). GPU measurements only: cells of
the scripted engine are never in these files. Colours: validated categorical slots; every bar is named on the axis.
"""
import csv, sys, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e3e3df"
SETS = {
    "auto": (16, 4, [("flat_area", "flat fork\n(area documents per worker)", "#f47230"), ("hier", "explicit hierarchy\n(area node, fork of a fork)", "#00b894"),
                     ("auto_area", "automatic\n(layout + AUTO_LCP, no fork)", "#6a4ce2"), ("auto_area_plain", "one declared boundary,\nAUTO_LCP off", "#ee7fac")],
             "Flat fork, explicit hierarchy and automatic sharing: 16 workers in 4 areas, same token sequences"),
    "dyn": (16, 4, [("dyn_private", "every specialist reads\nthe documents itself", "#f47230"), ("dyn", "specialists forked from the\nscout that read them", "#00b894")],
            "A document found during the run: 16 specialists in 4 groups"),
}
PANELS = [("wall_s", "completion time, s", "%.0f", 1.0), ("prompt_rows_evaluated", "prompt rows evaluated, thousands", "%.1f", 1e-3),
          ("pool_global_gib_peak", "Global K/V in use, peak, GiB", "%.2f", 1.0), ("pool_local_gib_peak", "Local K/V in use, peak, GiB", "%.2f", 1.0)]


def main():
    kind, paths, out = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
    n, k, arms, title = SETS[kind]
    cells = collections.defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            if int(r["N"]) == n and int(r["areas"] or 0) == k and r["plan"] == "given" and not int(r["greedy"] or 0) and not int(r["timed_out"] or 0) and r.get("group_ended", "") in ("", "-1"):
                cells[r["arm"]].append(r)
    arms = [a for a in arms if cells.get(a[0])]
    fig, axs = plt.subplots(1, len(PANELS), figsize=(13.2, 1.3 + 0.75 * len(arms)), dpi=150, sharey=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    for ax, (col, label, fmt, scale) in zip(axs, PANELS):
        for i, (arm, name, colour) in enumerate(arms):
            v = [float(r[col]) * scale for r in cells[arm] if r.get(col, "") != ""]
            if not v:
                continue
            m = sum(v) / len(v)
            ax.barh(i, m, height=0.56, color=colour, edgecolor="white", linewidth=2)
            if len(v) > 1:
                ax.scatter(v, [i] * len(v), s=12, color=INK, zorder=3, edgecolors="white", linewidths=0.5)
            ax.annotate((fmt % m) + ("  (n=%d)" % len(v)), (max(v), i), textcoords="offset points", xytext=(9, 0), va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(arms))); ax.set_yticklabels([a[1] for a in arms], fontsize=8, color=INK)
        ax.set_xlabel(label, color=INK2, fontsize=9); ax.set_xlim(0, ax.get_xlim()[1] * 1.45)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0); ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    axs[0].invert_yaxis()                                        # shared axis: once; first arm on top
    fig.text(0.01, 0.01, "GPU measurements (one A100, Muse Glimmer 1.5 30B Q4_K), fixed fictional corpus on loopback, official sampling, each run its own process from <= 68 C. "
                         "Bar = mean, dots = runs. K/V pools are allocated at start: K/V in use is not device memory.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93)); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    main()
