#!/usr/bin/env python3
"""Figures of the native engine after the memory work: VRAM by layout, many agents, prefill."""
import glob, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#8e5bd0", "#9aa0a6"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titlecolor": INK,
})
R = "results/native_cuda/"
fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.3, 1.0], "wspace": 0.3})

# (a) VRAM for 128 resident sequences: first layout vs now (GiB, from the engines' own accounting)
parts = [("expert matrices", 63.477, 55.444, BLUE), ("other weights", 3.665 + 0.747 + 0.234, 3.666 + 0.747 + 0.234, AQUA),
         ("recurrent state, 128 sequences", 128 * 112.5 / 1024, 128 * 58.6 / 1024, ORANGE)]
bottom = [0, 0]
for name, old, new, col in parts:
    a.bar([0, 1], [old, new], bottom=bottom, color=col, width=0.55, label=name, edgecolor="white", linewidth=2)
    for i, v in enumerate([old, new]):
        a.text(i, bottom[i] + v / 2, f"{v:.1f}", ha="center", va="center", color="white", fontsize=9)
    bottom = [bottom[0] + old, bottom[1] + new]
for i, v in enumerate(bottom): a.text(i, v + (4.5 if i == 0 else 1.2), f"{v:.1f} GiB", ha="center", color=INK, fontsize=9.5)
a.axhline(80, color=MUTED, linewidth=1, linestyle=(0, (4, 3))); a.text(1.45, 81.2, "80 GiB card", ha="right", color=MUTED, fontsize=8.5)
a.set_xticks([0, 1]); a.set_xticklabels(["first layout\n4-bit IQ3_S\nfloat32 state", "now\nIQ3_S as stored\nfloat16 state"])
a.set_ylim(0, 96); a.set_ylabel("GiB, before K/V pages and workspace"); a.grid(axis="x", visible=False)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=8.5, ncol=1, handlelength=1.2)
a.set_title("VRAM for weights and 128 resident states", loc="left")

# (b) many agents
rows = []
for f in glob.glob(R + "agents/bench_resident_*.txt"):
    for l in open(f):
        m = re.match(r"\s*(\d+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \|\s+([\d.]+)\s+([\d.]+) \|", l)
        if m: rows.append(tuple(float(x) for x in m.groups()))
rows.sort()
x = [r[0] for r in rows]
b.plot(x, [r[6] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2, label="generated")
for r in rows: b.annotate(f"{r[6]:.0f}", (r[0], r[6]), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)
b.axhline(400, color=MUTED, linewidth=1, linestyle=(0, (4, 3))); b.text(x[-1] + 10, 384, "400 tok/s target", color=MUTED, fontsize=8.5, ha="right", va="top")
b.set_xticks(x); b.set_xticklabels([str(int(v)) for v in x]); b.set_ylim(0, 600); b.set_xlim(x[0] - 12, x[-1] + 12)
b.set_xlabel("logical agents (128 state buffers on the GPU)")
b.set_ylabel("generated tokens/s, prompt tokens excluded")
b.set_title("Agents generating bursts and waiting for tools (90 s per point)", loc="left")

# (c) prefill
pts = [(1, None)]
txt = open(R + "prefill/prefill_test.txt").read()
single = float(re.search(r"token by token ([\d.]+) tokens/s", txt).group(1))
pts = [(1, single)] + [(int(n), float(v)) for n, v in re.findall(r"runs of\s+(\d+) tokens: [\d.]+ s \(([\d.]+) tokens/s", txt)]
c.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2)
for n, v in pts: c.annotate(f"{v:.0f}", (n, v), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)
c.set_xscale("log", base=2); c.set_xticks([p[0] for p in pts]); c.set_xticklabels([str(p[0]) for p in pts], fontsize=8.5)
c.set_ylim(0, 860); c.set_xlabel("tokens of one sequence per step"); c.set_ylabel("prompt tokens/s, one sequence")
c.set_title("Prompt evaluation in runs of one sequence", loc="left")
fig.suptitle("HOUSHO native CUDA engine on one A100 80GB, Qwen3.8 Flash Next (measured 2026-12-19/20)", x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
out = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/native_scaling.png"
fig.savefig(out); print("wrote", out)
