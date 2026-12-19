#!/usr/bin/env python3
"""Figure of the stored-state precision study: divergence from the float32 state by position."""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"float16": "#257de0", "bfloat16": "#f47230", "int8 / 128 values": "#00b894", "int8 / 16 values": "#8e5bd0"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titlecolor": INK,
})

def parse(path):
    out, name = {}, None
    for l in open(path):
        m = re.match(r"^(\S.*?)\s{2,}(\d+-\d+|all)\s+([\d.]+)%\s+(\S+)\s+(\S+)\s+(\S+)", l)
        m2 = re.match(r"^\s+(\d+-\d+|all)\s+([\d.]+)%\s+(\S+)\s+(\S+)\s+(\S+)", l)
        if m: name = m.group(1).strip(); rng, vals = m.group(2), m.groups()[2:]
        elif m2 and name: rng, vals = m2.group(1), m2.groups()[1:]
        else: continue
        out.setdefault(name, {})[rng] = tuple(float(v) for v in vals)
    return out

d = "results/native_cuda/state/"
texts = [("code", "source code"), ("english", "English (licence text)"), ("japanese", "Japanese prose")]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
for ax, (key, title) in zip(axes, texts):
    st, ct = parse(d + f"study_{key}.txt"), parse(d + f"control_{key}.txt")
    buckets = [b for b in st["float16, every step"] if b != "all"]
    x = range(len(buckets))
    for label, color in COL.items():
        y = [st[label + ", every step"][b][1] for b in buckets]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1, label=label)
    cb = [b for b in buckets if b in ct["control: last bit cleared, every step"]]
    ax.plot(range(len(cb)), [ct["control: last bit cleared, every step"][b][1] for b in cb], color=MUTED, linewidth=1.6, linestyle=(0, (4, 3)), marker="o", markersize=4,
            label="control: float32, last bit cleared")
    ax.set_yscale("log"); ax.set_xticks(list(x)); ax.set_xticklabels(buckets, fontsize=8.5)
    ax.set_title(title, loc="left"); ax.set_xlabel("position in the text")
axes[0].set_ylabel("mean KL from the float32 state, nats")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=5, frameon=False, fontsize=9)
fig.suptitle("Delta-net state stored in another precision after every step: divergence of the next-token distribution from the float32 state, teacher-forced (measured)",
             x=0.01, ha="left", fontsize=10.5, color=INK, y=1.07)
out = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/native_state_precision.png"
fig.savefig(out); print("wrote", out)
