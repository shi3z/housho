#!/usr/bin/env python3
"""Figures of the native CUDA engine: throughput by number of sequences, and the sustained run."""
import re, sys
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
d = "results/native_cuda/model/"
cold = [(int(a), float(b)) for a, b in re.findall(r"^(\d+) sequences x \d+ tokens: [\d.]+ s, ([\d.]+) tok/s", open(d + "bench_cold.txt").read(), re.M)]
sus_txt = open(d + "bench_sustained32.txt").read()
sus = [(float(t), float(r)) for t, r in re.findall(r"step\s+\d+ \(\s*([\d.]+) s\): ([\d.]+) tok/s over the last", sus_txt)]
steps = [int(s) for s in re.findall(r"step\s+(\d+) \(", sus_txt)]
temps = []
for l in open(d + "bench_sustained32_gpu.log"):
    f = l.split(", ")
    if len(f) > 3: temps.append(int(f[1]))

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2))
x, y = zip(*cold)
a.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2)
for xi, yi in cold:
    a.annotate(f"{yi:.0f}", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)
a.axhline(400, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
a.annotate("400 tok/s target", (1, 400), xytext=(0, 4), textcoords="offset points", color=MUTED, fontsize=8.5)
a.set_xscale("log", base=2); a.set_xticks(list(x)); a.set_xticklabels([str(v) for v in x])
a.set_ylim(0, max(y) * 1.18)
a.set_xlabel("sequences decoded together"); a.set_ylabel("generated tokens per second, all sequences")
a.set_title("Cold burst: 256 tokens per sequence, contexts up to 288 positions", loc="left")

t, r = zip(*sus)
b.plot(steps, r, color=BLUE, linewidth=2)
b.axvline(2051 - 32, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
b.annotate("block selection starts\n(2,051 positions)", (2051 - 32, max(r)), xytext=(6, -4), textcoords="offset points", color=MUTED, fontsize=8.5, va="top")
b.set_ylim(0, max(r) * 1.18)
b.set_xlabel("decode step (= generated tokens per sequence; context grows with it)"); b.set_ylabel("tokens per second, all 32 sequences")
b.set_title(f"Sustained: 32 sequences x {steps[-1]} tokens, {t[-1] / 60:.1f} min, GPU {min(temps)}-{max(temps)} C", loc="left")
fig.suptitle("HOUSHO native CUDA engine, Qwen3.8 Flash Next on one A100 80GB: whole-model greedy decoding (measured)", x=0.01, ha="left", fontsize=11, color=INK, y=1.02)
out = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/native_cuda_throughput.png"
fig.savefig(out)
print("wrote", out)
