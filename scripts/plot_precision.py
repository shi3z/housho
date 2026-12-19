#!/usr/bin/env python3
"""Plot the native precision-sensitivity experiment (results/precision/*.jsonl)."""
import collections, glob, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titlecolor": INK,
})
OPS = [("router_in", "MoE router input"), ("expert_in", "Expert GEMM input"), ("norm_out", "RMSNorm output"),
       ("gdn_proj_in", "GDN projection input"), ("gdn_state", "GDN recurrent state"), ("kv_cache", "Attention K/V"),
       ("out_proj_in", "Output projection input")]
FMT = [("f16", "FP16", BLUE, "o"), ("bf16", "BF16", ORANGE, "s"), ("int8", "INT8", AQUA, "D")]

src = sys.argv[1] if len(sys.argv) > 1 else "results/precision"
out = sys.argv[2] if len(sys.argv) > 2 else "docs/figures/precision_sensitivity.png"
rows = collections.defaultdict(list)
for f in sorted(glob.glob(src + "/sensitivity_*.jsonl")):
    for l in open(f):
        d = json.loads(l)
        if d["row"] == "variant":
            rows[(d["op"], d["fmt"])].append(d)

panels = [("expert_set_agreement", "Expert sets identical to FP32 (fraction of decisions)", lambda d: d["expert_set_agreement"]),
          ("kl", "Mean KL of next-token distribution vs FP32 (nats, log)", lambda d: max(d["kl_mean"], 1e-9)),
          ("ppl", "Perplexity relative to FP32 run", lambda d: d["ppl"] / d["ppl_baseline"])]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for ax, (key, title, fn) in zip(axes, panels):
    for i, (op, _) in enumerate(OPS):
        for j, (fmt, name, color, marker) in enumerate(FMT):
            ds = rows.get((op, fmt), [])
            y = len(OPS) - 1 - i + (1 - j) * 0.24
            xs = [fn(d) for d in ds]
            if not xs: continue
            ax.plot([min(xs), max(xs)], [y, y], color=color, linewidth=2, alpha=0.35, solid_capstyle="round")
            ax.plot(xs, [y] * len(xs), linestyle="none", marker=marker, markersize=6, color=color,
                    markeredgecolor="white", markeredgewidth=1, label=name if i == 0 else None)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.set_yticks(range(len(OPS))); ax.set_yticklabels([n for _, n in reversed(OPS)])
    ax.grid(axis="y", visible=False)
    if key == "kl": ax.set_xscale("log")
    if key == "ppl": ax.axvline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=3, fontsize=9.5, bbox_to_anchor=(0.99, 1.07), title="Precision of that one operand")
fig.suptitle("Qwen3.8 Flash Next, native CPU reference: one operand at reduced precision, everything else FP32\n"
             "one point per text (English, Japanese, source code; 96 tokens each, 4,608 router decisions per text)",
             x=0.01, ha="left", fontsize=10.5, color=INK, y=1.06)
fig.savefig(out)
print("wrote", out)
