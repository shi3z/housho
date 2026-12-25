#!/usr/bin/env python3
"""Figures of docs/engine-optimizations.md.

    python3 scripts/plot_engine_opt.py            # writes docs/figures/engine-opt/*.png

CPU only (matplotlib, Agg). Every plotted number is copied from a committed file; the source path and branch stand
beside it. Nothing is simulated or interpolated; schematic figures (1, 2, 6b) say so in their titles.
Abbreviations of the sources:
  STATUS   docs/muse-glimmer-status.md                      (branch muse-int)
  TC/      results/muse-tc/                                 (branch muse-int)
  INT/     results/muse-int/                                (branch muse-int)
  RING/    results/muse_glimmer/kv_ring/                    (branch muse-int)
  LOAD/    results/official_benchmarks/dev_load_switches/   (branch main)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "figures", "engine-opt")

# categorical palette, fixed order (colour-blind-safe set; a series keeps its colour in every figure)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
INK, INK2, GRID, FAINT = "#191919", "#666666", "#e4e4e4", "#f3f3f3"

plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.dpi": 150, "savefig.facecolor": "white", "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})


def finish(fig, name, title, caption, top=0.86, bottom=0.17, **kw):
    fig.suptitle(title, x=0.012, y=0.985, ha="left", va="top", fontsize=11.5, fontweight="bold")
    fig.text(0.012, 0.012, caption, ha="left", va="bottom", fontsize=8.0, color=INK2)
    fig.subplots_adjust(top=top, bottom=bottom, **kw)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc="white", ec=INK2, fs=9, weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight, color=color)


def arrow(ax, a, b, text=None, dx=0.1, dy=0.0, ha="left"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.0, color=INK2, shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, fontsize=7.8, color=INK2, ha=ha, va="center")


# ---------------------------------------------------------------------------------------------------------------
def fig1_architecture():
    """Schematic. Names from include/housho/native/cuda/gpu_model.h, kv.h (muse-int) and docs/ARCHITECTURE.md (main)."""
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 14.4)
    ax.axis("off")
    L1, L2, L3 = "#e8f1fd", "#fdeee6", "#e3f6f1"
    box(ax, 0.5, 12.3, 6.4, 1.5, "Harbor harness + task containers\n(tools run in Docker,\none network per trial)", fc=FAINT, fs=8.6)
    box(ax, 8.0, 12.3, 6.6, 1.5, "housho-serve: sessions, agent adapter,\nchat template, tool-call parser,\ncontext budget, stall handling, compaction", fc=FAINT, fs=8.4)
    box(ax, 15.7, 12.3, 5.8, 1.5, "token ledger, /v1/stats\n(per-pool K/V bytes,\nstep-kind timers)", fc=FAINT, fs=8.6)
    box(ax, 4.2, 9.6, 13.6, 1.7,
        "Scheduler (one thread owns the GPU): logical contexts, forks, prefix snapshots,\n"
        "continuous batching = decoding rows + chunked prompt rows in ONE pass per step,\n"
        "memory commitment, residency / rotation, optional row-selection policies (default off)", fc="white", fs=8.4)
    box(ax, 4.2, 7.5, 13.6, 1.2, "Engine adapter (engine_native.cpp)  ->  GpuModel interface: one virtual call per engine method",
        fc="white", weight="bold", fs=8.8)
    box(ax, 0.5, 3.6, 9.6, 3.0,
        "QwenGpu  (architecture qwen4exp)\nfrozen at tag qwen-freeze-20261224\n\n"
        "48 layers, 512 experts (MoE), 36 recurrent delta-net\nlayers, 12 block-sparse attention layers\n"
        "per sequence: recurrent state 58.6 MiB + positional\npages -> state seats, state eviction (VCM3)", fc=L2, fs=8.4)
    box(ax, 11.9, 3.6, 9.6, 3.0,
        "MuseGpu  (architecture muse-glimmer)\ncurrent development, branch muse-int\n\n"
        "52 dense layers, Q4_K weights in the tile layout,\nTensor-Core fused dequantisation + GEMM, fast attention\n"
        "per sequence: K/V pages only (no recurrent state)\n-> state_seats() = 0, seat logic switched off", fc=L1, fs=8.4)
    box(ax, 0.5, 0.5, 6.4, 2.2, "KvManager: one pool,\nref-counted pages of 64 positions,\nfork by reference, copy on write", fc=L3, fs=8.2)
    box(ax, 7.6, 0.5, 6.8, 2.2, "Muse ring K/V: two KvManager pools\nglobal: 13 full-attention layers,\nwhole context\nlocal: 39 window layers, last 2,048", fc=L3, fs=8.2)
    box(ax, 15.1, 0.5, 6.4, 2.2, "Host tier (optional): pinned host\nRAM, copies on a transfer stream\nordered by CUDA events;\nthird tier: file on SSD", fc=L3, fs=8.2)
    arrow(ax, (6.9, 13.05), (8.0, 13.05))
    arrow(ax, (8.0, 12.7), (6.9, 12.7))
    ax.text(7.45, 13.95, "tool calls /\nresults", fontsize=7.4, color=INK2, ha="center", va="center")
    arrow(ax, (11.3, 12.3), (11.3, 11.3), "generate(ctx, tokens)", dx=0.15)
    arrow(ax, (17.0, 11.3), (18.2, 12.3), "counters", dx=0.25)
    arrow(ax, (11.0, 9.6), (11.0, 8.7), "decode(batch)", dx=0.15)
    arrow(ax, (7.5, 7.5), (5.3, 6.6))
    arrow(ax, (14.5, 7.5), (16.7, 6.6))
    arrow(ax, (3.7, 3.6), (3.7, 2.7))
    arrow(ax, (14.0, 3.6), (11.5, 2.7))
    arrow(ax, (6.9, 1.6), (7.6, 1.6))
    arrow(ax, (14.4, 1.3), (15.1, 1.3))
    arrow(ax, (15.1, 1.9), (14.4, 1.9))
    finish(fig, "fig1_architecture.png", "Figure 1. HOUSHO native engine: two backends behind one GpuModel interface (schematic)",
           "Schematic, not to scale; no measured value. Component names: include/housho/native/cuda/gpu_model.h, kv.h, "
           "src/scheduler (branch muse-int); docs/ARCHITECTURE.md (main).", top=0.93, bottom=0.07, left=0.02, right=0.98)


# ---------------------------------------------------------------------------------------------------------------
def fig2_layers():
    """Layer pattern and K/V bytes: muse-study/official-model.md (study notes outside the repository) sections 1.1, 2, 2.1
    (GGUF key sliding_window_pattern = [T,T,T,F] x 13; 13,312 B and 39,936 B per position)."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(-1.5, 53.5)
    ax.set_ylim(-5.2, 3.6)
    ax.axis("off")
    for l in range(52):
        glob = l % 4 == 3
        ax.add_patch(Rectangle((l + 0.06, 0), 0.88, 1.6, fc=ORANGE if glob else BLUE, ec="white", lw=0.5))
        if glob or l == 0:
            ax.text(l + 0.5, -0.35, str(l), ha="center", va="top", fontsize=7.5, color=INK2)
    ax.text(-1.2, 0.8, "layer", ha="right", va="center", fontsize=8.5, color=INK2, rotation=90)
    ax.add_patch(Rectangle((0.06, 2.55), 0.88, 0.55, fc=BLUE, ec="white"))
    ax.text(1.3, 2.82, "39 local layers (l % 4 != 3): causal window of\n2,048 positions, RoPE on Q and K", va="center", fontsize=9)
    ax.add_patch(Rectangle((30.06, 2.55), 0.88, 0.55, fc=ORANGE, ec="white"))
    ax.text(31.3, 2.82, "13 global layers (l = 3, 7, ..., 51): full causal attention,\nno positional encoding", va="center", fontsize=9)
    box(ax, 0.0, -4.6, 25.0, 3.1,
        "K/V kept by the local layers (local pool, ring)\n"
        "K after QK-norm + RoPE, V raw: 2 K/V heads x 128, float16\n"
        "39 x 1,024 B = 39,936 B per position,\nonly for the last 2,048 positions (older pages are released)",
        fc="#e8f1fd", ec=BLUE, fs=8.8)
    box(ax, 27.0, -4.6, 25.0, 3.1,
        "K/V kept by the global layers (global pool)\n"
        "K after QK-norm (no rotation), V raw: 2 K/V heads x 128, float16\n"
        "13 x 1,024 B = 13,312 B per position,\nfor the whole context",
        fc="#fdeee6", ec=ORANGE, fs=8.8)
    finish(fig, "fig2_muse_layers.png", "Figure 2. Muse Glimmer 1.5 30B: 52 layers, every fourth one global (structure; no measurement)",
           "Structure from the GGUF metadata (sliding_window_pattern [T,T,T,F] x 13, window 2,048, 32 query heads over 2 K/V heads):\n"
           "muse-study/official-model.md sections 1.1, 2 and 2.1. Bytes per position are ARITHMETIC on the tensor shapes.",
           top=0.9, bottom=0.12, left=0.03, right=0.98)


# ---------------------------------------------------------------------------------------------------------------
def fig3_linears():
    # "(products of the 52 layers together ... ms)" of the decode sections, context about 1,000, 1,410-1,380 MHz, one run
    batch = [1, 8, 16, 32, 64, 128]
    scalar = [34.670, 95.958, 176.259, 331.217, 638.626, None]  # TC/74_scalar_speed.sh.log lines 73, 93, 113, 133, 154
    tc = [14.433, 15.887, 23.155, 33.573, 39.457, 69.417]       # TC/79c2_tc_final2.sh.log lines 383, 403, 423, 443, 463, 484
    # one matrix, blk.0.ffn_up.weight [6656 -> 19968]: TC/79c_tc_dispatch.sh.log lines 19-88 (TFLOPS column)
    T = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    tf_scalar = [1.55, 2.84, 4.25, 4.51, 4.68, 4.82, 4.94, 5.11, 5.23, 5.29, 3.56]
    tf_cublas = [1.57, 3.12, 6.15, 12.04, 23.53, 47.90, 94.13, 169.27, 212.69, 226.83, 222.39]
    tf_tile = [4.27, 8.34, 15.96, 31.15, 42.33, 64.70, 111.18, 111.90, 121.10, 126.52, 127.19]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.28})
    xs = range(len(batch))
    a.plot(xs[:5], scalar[:5], "-o", color=ORANGE, lw=2, ms=6)
    a.plot(xs, tc, "-o", color=BLUE, lw=2, ms=6)
    a.set_yscale("log")
    a.set_ylim(8, 1200)
    a.set_xticks(list(xs))
    a.set_xticklabels([str(v) for v in batch])
    a.set_xlabel("decoding rows per step")
    a.set_ylabel("ms per step, all linear layers of the 52 layers (log scale)")
    a.set_title("Linear layers of one decode step")
    for i, v in enumerate(scalar[:5]):
        a.annotate(f"{v:.0f}" if v >= 100 else f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK)
    for i, v in enumerate(tc):
        a.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=INK)
    a.text(3.0, 520, "scalar float32 kernels", color=INK, fontsize=9, ha="right")
    a.text(3.7, 12.5, "Tensor-Core tile kernels (default)", color=INK, fontsize=9, ha="center")
    a.text(4.35, 610, "128 rows:\nscalar not run", color=INK2, fontsize=7.8, ha="left", va="center")

    b.plot(T, tf_cublas, "-o", color=AQUA, lw=2, ms=5)
    b.plot(T, tf_tile, "-o", color=BLUE, lw=2, ms=5)
    b.plot(T, tf_scalar, "-o", color=ORANGE, lw=2, ms=5)
    b.set_xscale("log", base=2)
    b.set_xticks(T)
    b.set_xticklabels([str(t) for t in T], fontsize=8)
    b.set_xlim(0.8, 1400)
    b.set_ylim(0, 250)
    b.set_xlabel("tokens (rows) in the product")
    b.set_ylabel("TFLOPS")
    b.set_title("One matrix: blk.0.ffn_up, 6,656 -> 19,968")
    b.text(150, 236, "cuBLAS FP16 GEMM on weights expanded\nto FP16 (yardstick only: not in the engine,\nrows not batch-invariant)", fontsize=8, ha="right", va="top")
    b.text(1300, 100, "fused Q4_K tile kernel\n127 at 1,024 tokens", fontsize=8, ha="right", va="top")
    b.text(1300, 14, "scalar kernel, about 5", fontsize=8, ha="right", va="bottom")
    finish(fig, "fig3_linears.png", "Figure 3. Linear layers: scalar float32 vs fused Q4_K Tensor-Core kernels (MEASURED, one run each)",
           "Left: 'products of the 52 layers together' of the step profile, context about 1,000, 68-78 C, 1,380-1,410 MHz; "
           "results/muse-tc/74_scalar_speed.sh.log and 79c2_tc_final2.sh.log (muse-int).\n"
           "Right: microbenchmark results/muse-tc/79c_tc_dispatch.sh.log; the tile rows ran at 1,380 -> 1,305 MHz. "
           "Another run (79_tc_gemm_bench5.sh.log) gives 138 TFLOPS at 1,024 tokens.", top=0.87, bottom=0.2)


# ---------------------------------------------------------------------------------------------------------------
def fig4_decode():
    # STATUS section 4.2, table FORKS (slot logs INT/slot_logs/36a_int_grid_forks.sh.log); COLD, 8 steps per cell
    rows = [1, 8, 16, 32, 64, 128]
    grid = {"2,048": [37, 264, 395, 547, 909, 1074], "8,192": [33, 235, 349, 474, 767, 902],
            "32,768": [24, 164, 240, 304, 468, 433], "65,536": [18, 117, 169, 206, 199, 266]}
    cols = {"2,048": BLUE, "8,192": ORANGE, "32,768": AQUA, "65,536": YELLOW}
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    xs = list(range(len(rows)))
    for k, v in grid.items():
        ax.plot(xs, v, "-o", color=cols[k], lw=2, ms=6)
    ax.text(5.08, 1074, "context 2,048", va="center", fontsize=9)
    ax.text(5.08, 902, "8,192", va="center", fontsize=9)
    ax.text(5.08, 433, "32,768", va="center", fontsize=9)
    ax.text(5.08, 266, "65,536", va="center", fontsize=9)
    # STATUS section 4.4 (INT/slot_logs/38_int_sustain64.sh.log): 64 distinct sequences, 360 s, context 2,048 -> 5,721:
    # 30-s windows 2..11 between 592 and 746 tok/s; from the second minute 592..650; first window 876
    ax.plot([4, 4], [592, 650], color=INK, lw=3.0, solid_capstyle="butt")
    ax.plot([4], [621], marker="D", color=INK, ms=6)
    ax.annotate("STEADY-STATE HOT, 64 sequences,\ncontext 2,048 -> 5,721, 83-84 C:\n592-650 tok/s from the second minute",
                (4, 621), textcoords="data", xytext=(-0.2, 1010), fontsize=8.5, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("streaming-kernel fallback:\nscores exceed the 272 MiB workspace\n(128 x 32,768; 64 and 128 x 65,536)",
                (4, 199), textcoords="data", xytext=(2.15, 70), fontsize=8, color=INK2, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    for y in (400, 600, 800):
        ax.axhline(y, color=INK2, lw=0.8, ls=(0, (4, 4)))
        ax.text(-0.28, y + 12, f"target {y}", fontsize=7.8, color=INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(r) for r in rows])
    ax.set_xlim(-0.3, 5.95)
    ax.set_ylim(0, 1150)
    ax.set_xlabel("decoding rows per step (forks of one sequence)")
    ax.set_ylabel("generated tokens per second, all rows together")
    finish(fig, "fig4_decode_grid.png", "Figure 4. Muse pure decode: tok/s by rows per step and context (MEASURED, COLD, one run per cell)",
           "Synthetic whole-model decode, tc + fast attention, 8 steps per cell, each cell started at <= 68 C; the 128-row cells at 2,048 and 8,192 "
           "lost clock during the cell.\nSource: docs/muse-glimmer-status.md sections 4.2 and 4.4 (muse-int), logs "
           "results/muse-int/slot_logs/36a_int_grid_forks.sh.log, 38_int_sustain64.sh.log.\nPrompt tokens are not counted.",
           top=0.9, bottom=0.18)


# ---------------------------------------------------------------------------------------------------------------
def fig5_prefill():
    # STATUS section 4.3 (INT/slot_logs/36b_int_grid_prefill.sh.log lines 16-40), one sequence, 1,290..1,395 MHz
    pos = [0, 8192, 32768]
    c256, c1024 = [1595, 1005, 516], [1699, 1042, 549]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True, gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.08})
    a.plot(pos, c1024, "-o", color=BLUE, lw=2, ms=6)
    a.plot(pos, c256, "-o", color=ORANGE, lw=2, ms=6)
    for x, v in zip(pos, c1024):
        a.annotate(f"{v:,}", (x, v), textcoords="offset points", xytext=(8, 6), fontsize=8.5)
    a.text(20000, 880, "1,024-row chunks", fontsize=9)
    a.text(17500, 610, "256-row chunks", fontsize=9, ha="right")
    for y in (1000, 2000):
        a.axhline(y, color=INK2, lw=0.8, ls=(0, (4, 4)))
        b.axhline(y, color=INK2, lw=0.8, ls=(0, (4, 4)))
    a.text(33500, 2030, "target 2,000", fontsize=7.8, color=INK2, ha="right")
    a.text(33500, 1030, "target 1,000", fontsize=7.8, color=INK2, ha="right")
    a.set_xticks(pos)
    a.set_xticklabels(["0", "8,192", "32,768"])
    a.set_xlim(-1500, 35000)
    a.set_ylim(0, 2150)
    a.set_xlabel("context position at which the chunk is evaluated")
    a.set_ylabel("prompt tokens (rows) per second")
    a.set_title("Bench: one sequence, nothing else in the step")
    # inside the scheduler, STEADY-STATE HOT; STATUS section 5 "Prefill inside the scheduler" and section 4.8
    runs = ["8 real\nagents,\nbudget 12k", "16 real\nagents,\nbudget 12k", "8 real\nagents,\n48k (A1)",
            "8 real\nagents,\n48k (B1)", "256 synthetic\nagents\nx 8K"]
    vals = [678, 694, 581, 524, 664]
    b.plot(range(len(vals)), vals, "D", color=AQUA, ms=8, ls="none")
    for i, v in enumerate(vals):
        b.annotate(str(v), (i, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
    b.set_xticks(range(len(vals)))
    b.set_xticklabels(runs, fontsize=8)
    b.set_xlim(-0.6, len(vals) - 0.4)
    b.set_title("Inside the scheduler (mixed with decoding rows, hot)")
    b.tick_params(axis="y", length=0)
    finish(fig, "fig5_prefill.png", "Figure 5. Muse prefill rate: bench by context position vs inside the scheduler (MEASURED, one run each)",
           "Left: synthetic, slightly throttled (1,290-1,395 MHz); filling 0 -> 65,536 took 138.6 s = 473 tok/s (hot at the end).\n"
           "Right: prompt rows per second of prefill time, 84 C, clock 555-1,200 MHz, contexts mixed. "
           "Prefill tokens are never added to generated tok/s.\nSource: docs/muse-glimmer-status.md sections 4.3, 4.8 and 5 (muse-int).",
           top=0.87, bottom=0.24)


# ---------------------------------------------------------------------------------------------------------------
def fig6_ring():
    # "CAP ring=R ctx=C: N sequences with private pages fit in a pool of 61.57 GiB": RING/cap_<C>_ring<R>.log
    ctx = ["2,048", "8,192", "32,768", "65,536"]
    off, on = [606, 151, 37, 18], [588, 336, 124, 67]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.12})
    w = 0.36
    for i in range(4):
        a.bar(i - w / 2 - 0.02, off[i], w, color=ORANGE, zorder=3)
        a.bar(i + w / 2 + 0.02, on[i], w, color=BLUE, zorder=3)
        a.text(i - w / 2 - 0.02, off[i] * 1.08, str(off[i]), ha="center", fontsize=8.5)
        a.text(i + w / 2 + 0.02, on[i] * 1.08, str(on[i]), ha="center", fontsize=8.5)
    a.set_yscale("log")
    a.set_ylim(10, 1500)
    a.set_xticks(range(4))
    a.set_xticklabels(ctx)
    a.set_xlabel("positions per sequence")
    a.set_ylabel("sequences with private pages that fit (log scale)")
    a.set_title("Capacity of a 61.57 GiB K/V pool (MEASURED)")
    a.grid(axis="x", visible=False)
    a.legend(handles=[Rectangle((0, 0), 1, 1, fc=ORANGE), Rectangle((0, 0), 1, 1, fc=BLUE)],
             labels=["one pool (ring off)", "ring: global + local pool"], loc="upper right", fontsize=8.5)

    b.set_xlim(0, 20)
    b.set_ylim(0, 10)
    b.axis("off")
    b.set_title("Lifetime of local-pool pages (schematic)")
    b.text(0.2, 9.1, "pages of 64 positions, sequence position ->", fontsize=8.2, color=INK2)
    # live sequence: released pages, snapshot-held page, window pages
    y1 = 6.6
    for i in range(16):
        x = 0.4 + i * 1.15
        if i < 5:
            fc, ec, ls = "white", "#b0b0b0", (0, (2, 2))
        elif i < 15:
            fc, ec, ls = BLUE, "white", "-"
        else:
            fc, ec, ls = "#9dc8f7", "white", "-"
        b.add_patch(Rectangle((x, y1), 1.05, 1.0, fc=fc, ec=ec, lw=0.9, ls=ls))
    b.text(0.4, y1 + 1.2, "live sequence", fontsize=8.6, fontweight="bold")
    b.annotate("", xy=(0.4 + 5 * 1.15, y1 - 0.25), xytext=(0.4 + 15 * 1.15 - 0.1, y1 - 0.25), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
    b.text(0.4 + 10.5 * 1.15, y1 - 0.7, "window: last 2,048 positions = at most 33 pages read", fontsize=8, ha="center", color=INK)
    b.text(0.4 + 2.5 * 1.15, y1 - 1.45, "trim(): this sequence's reference\ndropped; page freed if it was the last", fontsize=8, ha="center", color=INK)
    b.annotate("", xy=(0.4 + 2.5 * 1.15, y1 - 0.05), xytext=(0.4 + 2.5 * 1.15, y1 - 0.95), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    b.text(0.4 + 15.5 * 1.15, y1 + 1.2, "partial page\n(the only one written)", fontsize=7.6, ha="center", color=INK2)
    y2 = 2.6
    for i in range(16):
        x = 0.4 + i * 1.15
        if 2 <= i < 9:
            b.add_patch(Rectangle((x, y2), 1.05, 1.0, fc=ORANGE, ec="white", lw=0.9))
        else:
            b.add_patch(Rectangle((x, y2), 1.05, 1.0, fc="white", ec="#d0d0d0", lw=0.7, ls=(0, (2, 2))))
    b.text(0.4, y2 + 1.2, "parked snapshot taken earlier (a fork that is not stepped)", fontsize=8.6, fontweight="bold")
    b.text(0.4 + 5.5 * 1.15, y2 - 0.55, "holds its own references to the pages of ITS window", fontsize=8, ha="center")
    b.text(0.2, 0.75, "A page returns to the free list only when its last reference is dropped (live sequence, fork or snapshot).\n"
                      "Full pages are immutable; nothing is moved or overwritten in place. Global-pool pages are never trimmed.",
           fontsize=7.9, color=INK2, va="center")
    finish(fig, "fig6_ring_kv.png", "Figure 6. Ring K/V: capacity with and without the ring, and how window pages are released",
           "Left: muse_kv_ring_check --mode cap, 4 layers evaluated, copies of one sequence made private; one run per cell; "
           "results/muse_glimmer/kv_ring/cap_<ctx>_ring<0|1>.log (muse-int).\n"
           "Right: schematic of include/housho/native/cuda/kv.h ('Window pool'); not a measurement.", top=0.87, bottom=0.16)


# ---------------------------------------------------------------------------------------------------------------
def fig7_agents():
    # old model: LOAD/load_default_p8/summary.json, load_default_p16/summary.json (main)
    # Muse: INT/agents/muse_p8, muse_p16, muse_b32k_p8, INT/stall/muse_stall_{A1,B1,B2,A2}/summary.json (muse-int)
    names = ["old model\n8 agents\nbudget 12k", "Muse\n8 agents\n12k", "old model\n16 agents\n12k", "Muse\n16 agents\n12k",
             "Muse 8\n32k", "Muse 8\n48k A1", "Muse 8\n48k B1", "Muse 8\n48k B2", "Muse 8\n48k A2"]
    tok = [51.3, 67.8, 70.7, 71.5, 58.9, 61.0, 59.8, 63.1, 62.9]
    sph = [4.125, 8.739, 8.989, 4.482, 5.272, 9.983, 11.045, 10.643, 10.548]
    solved = ["2/8", "3/8", "5/16", "2/16", "2/8", "4/8", "4/8", "4/8", "4/8"]
    col = [ORANGE, BLUE, ORANGE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE]
    fig, (a, b) = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True, gridspec_kw={"hspace": 0.2})
    xs = range(len(names))
    a.bar(xs, tok, 0.58, color=col, zorder=3)
    for i, v in enumerate(tok):
        a.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5)
    a.set_ylim(0, 90)
    a.set_ylabel("generated tokens/s over wall time")
    a.set_title("Generated tokens per second over the wall time of the job (prompt tokens not counted)")
    a.grid(axis="x", visible=False)
    a.legend(handles=[Rectangle((0, 0), 1, 1, fc=ORANGE), Rectangle((0, 0), 1, 1, fc=BLUE)],
             labels=["old model (Qwen hybrid), default engine", "Muse Glimmer 1.5 30B, tc + fast"], loc="upper right", ncol=2, fontsize=8.5)
    b.bar(xs, sph, 0.58, color=col, zorder=3)
    for i, v in enumerate(sph):
        b.text(i, v + 0.25, f"{v:.2f}\n({solved[i]})", ha="center", fontsize=8.2)
    b.set_ylim(0, 14.5)
    b.set_ylabel("solved tasks per GPU-busy hour")
    b.set_title("Solved per GPU-hour (solved / tasks in brackets)")
    b.grid(axis="x", visible=False)
    b.set_xticks(list(xs))
    b.set_xticklabels(names, fontsize=8.2)
    finish(fig, "fig7_real_agents.png",
           "Figure 7. Real agent load: DEVELOPMENT MEASUREMENTS on pilot tasks, ONE RUN EACH - not official scores",
           "Terminal-Bench 2.0 pilot tasks through Harbor, mode D, 20,000 generated tokens per session, official sampling; all runs STEADY-STATE HOT (84 C). "
           "A/B = stall rebuild / stall_append.\nOne run of 8 (16) tasks does not establish a difference in solving ability. Sources: summary.json of "
           "results/official_benchmarks/dev_load_switches/load_default_p{8,16} (main)\nand results/muse-int/agents/*, results/muse-int/stall/* (muse-int).",
           top=0.9, bottom=0.2)


# ---------------------------------------------------------------------------------------------------------------
def fig8_time_budget():
    # INT/agents/_analysis/<job>.time_budget.md, INT/stall/_analysis/<job>.time_budget.md: "% of wall" of the rows
    # decode (steps with decoding rows only + decoding rows of mixed steps), new prefill, re-prefill; other = 100 - sum
    runs = ["8 agents, budget 12,000\n(muse_p8)", "16 agents, budget 12,000\n(muse_p16)", "8 agents, budget 32,000\n(muse_b32k_p8)",
            "8 agents, budget 48,000\n(stall A1)", "8 agents, budget 48,000\n(stall A2)"]
    decode = [44.37 + 0.44, 36.18 + 0.95, 51.85 + 0.33, 63.00 + 0.26, 59.46 + 0.33]
    newp = [24.85, 32.72, 29.85, 24.84, 30.32]
    rep = [25.42, 28.06, 12.36, 7.19, 7.79]
    other = [100 - d - n - r for d, n, r in zip(decode, newp, rep)]
    parts = [("decode", decode, BLUE, "white"), ("new prefill", newp, AQUA, INK), ("re-prefill after compaction", rep, ORANGE, INK),
             ("idle and other", other, "#c9c9c9", INK)]
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ys = list(range(len(runs)))[::-1]
    left = [0.0] * len(runs)
    for name, vals, c, tc in parts:
        ax.barh(ys, vals, 0.55, left=left, color=c, edgecolor="white", linewidth=2, label=name, zorder=3)
        for i, v in enumerate(vals):
            if v >= 4:
                ax.text(left[i] + v / 2, ys[i], f"{v:.0f} %", ha="center", va="center", fontsize=8.8, color=tc)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(ys)
    ax.set_yticklabels(runs, fontsize=8.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the job's wall time, %")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, fontsize=8.8)
    finish(fig, "fig8_time_budget.png", "Figure 8. Wall time of a real-agent run by context budget (MEASURED / DERIVED, one run each)",
           "Muse, real agents (development measurements, not scores), STEADY-STATE HOT. Step kinds are measured; inside mixed steps the time is attributed by rows (DERIVED).\n"
           "Not a controlled comparison: the budget-48,000 runs also differ from the 12,000 runs in other session options.\n"
           "Source: results/muse-int/{agents,stall}/_analysis/*.time_budget.md (muse-int).", top=0.82, bottom=0.24, left=0.2)


# ---------------------------------------------------------------------------------------------------------------
def fig9_validation():
    # STATUS section 3 (run INT/slot_logs/30_int_core.sh.log): against reference B, tc + fast, FP16 K/V
    prompts = ["short\n34 tokens", "chat\n957 tokens", "long\n2,675 tokens"]
    mean, mean_lim = [0.00104, 0.00354, 0.00583], [0.015, 0.015, 0.015]
    mx, mx_lim = [0.0053, 0.176, 0.488], [0.05, 0.5, 0.5]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, vals, lim, title in ((a, mean, mean_lim, "mean |dlogit| over shared top-20"), (b, mx, mx_lim, "max |dlogit| over all positions")):
        for i in range(3):
            ax.plot([i - 0.33, i + 0.33], [lim[i], lim[i]], color=INK, lw=2.2, solid_capstyle="butt")
            ax.plot([i, i], [vals[i], lim[i]], color="#c9c9c9", lw=1.2, zorder=1)
            ax.plot([i], [vals[i]], "o", color=BLUE, ms=9, zorder=3)
            ax.text(i + 0.12, vals[i] * 0.86, f"{vals[i]:g}", va="center", fontsize=8.8)
            ax.text(i - 0.33, lim[i] * 1.12, f"limit {lim[i]:g}", fontsize=8, color=INK2, va="bottom")
        ax.set_yscale("log")
        ax.set_ylim(5e-4, 1.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(prompts)
        ax.set_xlim(-0.6, 2.7)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    a.set_ylabel("|dlogit| against reference B (log scale)")
    b.tick_params(axis="y", length=0)
    b.plot([2], [0.488], "o", color=ORANGE, ms=9, zorder=4)
    b.annotate("0.488 at position 2,078:\nat the limit, treated as FAILING", (2, 0.488), textcoords="offset points",
               xytext=(-150, -120), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    finish(fig, "fig9_validation.png", "Figure 9. Numerical validation against the independent FP32 reference (MEASURED, one run)",
           "Dots: GPU engine (Tensor-Core linears + fast attention, FP16 K/V) against reference B; bars: acceptance limits fixed before the run.\n"
           "Top-1 agreement 100 % / 99.8955 % / 99.9626 % (limit 99.5 %). Source: docs/muse-glimmer-status.md section 3 (muse-int), "
           "run results/muse-int/slot_logs/30_int_core.sh.log;\nlimits: muse-study/transformers-reference.md section 3.", top=0.87, bottom=0.22)


# ---------------------------------------------------------------------------------------------------------------
# Single-flight prefix wait (HOUSHO_PREFIX_WAIT=1 against the switch off). All numbers of figures 10-13:
# INT/singleflight/grid.csv (muse-int, commit f323bfd; columns: INT/singleflight/README.md), built by
# scripts/singleflight_grid_table.py from the SWEEP lines of INT/slot_logs/3zzb3_int_singleflight_grid_a.sh.log
# (harness prompt, 2K), 3zzb4_int_singleflight_grid_b.sh.log (8K, 16K) and 3zzb5_int_singleflight_grid_c.sh.log (32K).
# Greedy; 64..68 suffix tokens and 16 generated tokens per context; every block started at <= 68 C and ended at
# 83 C (hot-GPU times). Column uncached_run: "full" = the switch-off run of all n contexts exists; "first_K" = only
# its first K contexts ran (no uncached time or row count of the cell is measured).
SF_N = [1, 8, 32, 64, 128, 256]
# grid.csv columns submitted / evaluated (prompt rows), one list per prefix, in the order of SF_N
SF_SUBMITTED = {2048: [2112, 16909, 67645, 135294, 270589, 541182],       # rows 2-7
                3160: [3224, 25805, 103229, 206462, 412925, 825854],      # rows 8-13 (prefix "harness")
                8192: [8256, 66061, 264253, 528510, 1057021, 2114046],    # rows 14-19
                16384: [16448, 131597, 526397, 1052798, 2105597, 4211198],  # rows 20-25
                32768: [32832, 262669, 1050685, 2101374, 4202749, 8405502]}  # rows 26-31
SF_EVALUATED = {2048: [2112, 2573, 4157, 6270, 10493, 18942],
                3160: [3224, 3685, 5269, 7382, 11605, 20054],
                8192: [8256, 8717, 10301, 12414, 16637, 25086],
                16384: [16448, 16909, 18493, 20606, 24829, 33278],
                32768: [32832, 33293, 34877, 36990, 41213, 49662]}
HATCH_EC = "#8a8a8a"


def fig10_singleflight_startup():
    # grid.csv, prefix 2048: ttft_max (switch on) and base_ttft_max (switch off, full run: base_n == n) = "all started after"
    n = [1, 8, 32, 64, 128, 256]
    on = [1.271, 1.622, 4.181, 6.259, 10.721, 19.917]
    off = [1.268, 10.048, 45.748, 124.573, None, None]  # 128, 256: uncached_run "first_8", only the first 8 contexts ran uncached
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    w = 0.36
    for i in range(len(n)):
        if off[i] is not None:
            ax.bar(i - w / 2 - 0.02, off[i], w, color=ORANGE, zorder=3)
            ax.text(i - w / 2 - 0.02, off[i] * 1.1, f"{off[i]:.1f}", ha="center", fontsize=8.8)
        else:
            ax.text(i - w / 2 - 0.02, 1.12, "uncached: NOT RUN\n(no value drawn)", ha="center", va="bottom", fontsize=8.0, color=INK2, rotation=90)
        ax.bar(i + w / 2 + 0.02, on[i], w, color=BLUE, zorder=3)
        ax.text(i + w / 2 + 0.02, on[i] * 1.1, f"{on[i]:.1f}", ha="center", fontsize=8.8)
    ax.annotate("64 agents: 124.6 s -> 6.3 s\n(19.9x; both MEASURED)", (3 - w / 2 - 0.02, 124.573), textcoords="data", xytext=(3.75, 210),
                fontsize=9, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=14))
    ax.set_yscale("log")
    ax.set_ylim(1, 400)
    ax.set_yticks([1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_xticks(range(len(n)))
    ax.set_xticklabels([str(v) for v in n])
    ax.set_xlabel("agents started at the same instant (common prefix 2,048 tokens)")
    ax.set_ylabel("seconds until every agent has its first token (log scale)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=ORANGE), Rectangle((0, 0), 1, 1, fc=BLUE)],
              labels=["uncached: HOUSHO_PREFIX_WAIT off (default)", "single flight: HOUSHO_PREFIX_WAIT=1"], loc="upper left", fontsize=8.8)
    finish(fig, "fig10_singleflight_startup.png",
           "Figure 10. Start-up of agents sharing a 2K prefix: uncached vs single flight (MEASURED, one run per cell, hot)",
           "Muse, scheduler + engine, ring on, 1,024 prompt rows per pass; each context = 2,048 common + 64..68 own prompt tokens, 16 generated, greedy. "
           "Maximum TTFT of the cell.\nBlock started at <= 68 C and ended at 83 C; the uncached arm runs longer and therefore hotter (thermal confound not separated). "
           "Uncached runs above 64 agents were not executed.\nReplies equal to the uncached run in every cell (all contexts up to 64; first 8 contexts at 128 and 256). "
           "Source: results/muse-int/singleflight/grid.csv (muse-int).", top=0.9, bottom=0.2)


def fig11_singleflight_rows():
    # grid.csv, prefix 16384: submitted and evaluated. Uncached evaluation was run in full only at n = 1 (base_kind measured).
    sub, ev = SF_SUBMITTED[16384], SF_EVALUATED[16384]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    xs = list(range(len(SF_N)))
    ax.plot(xs, sub, "-o", color=ORANGE, lw=2, ms=6)
    ax.plot(xs, ev, "-o", color=BLUE, lw=2, ms=6)
    for i in xs:
        ax.annotate(f"{sub[i]:,}", (i, sub[i]), textcoords="offset points", xytext=(0, 8) if i else (6, 9), ha="center" if i else "left", fontsize=8.3)
        if i:
            ax.annotate(f"{ev[i]:,}", (i, ev[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.3)
    ax.text(2.45, 1.75e6, "prompt rows submitted\n(= rows an uncached start evaluates)", fontsize=9, ha="right", va="center")
    ax.text(3.0, 9.0e3, "prompt rows evaluated with single flight", fontsize=9, ha="center", va="center")
    ax.annotate("256 agents: 33,278 of 4,211,198\nrows evaluated = 0.79 %;\n99.21 % of the prefill not computed",
                (5, 33278), textcoords="data", xytext=(3.55, 1.1e5), fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=6))
    ax.set_yscale("log")
    ax.set_ylim(5e3, 1.2e7)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in SF_N])
    ax.set_xlim(-0.35, 5.45)
    ax.set_xlabel("agents started at the same instant (common prefix 16,384 tokens)")
    ax.set_ylabel("prompt rows (tokens) of the start, all agents (log scale)")
    finish(fig, "fig11_singleflight_rows.png",
           "Figure 11. Prefill removed at a 16K common prefix: rows evaluated vs submitted (MEASURED counts)",
           "One run per cell. Both curves are row counters of the single-flight run (HOUSHO_PREFIX_WAIT=1); the prefix was evaluated exactly once in every cell.\n"
           "The uncached run was executed in full at 1 agent only (above: the first 2 contexts, for the reply check), so NO uncached time is drawn;\n"
           "that an uncached start evaluates every submitted row is ARITHMETIC here (MEASURED where it ran: 2K up to 64 agents, 8K up to 8).\n"
           "Greedy, hot GPU (83 C at the end of the block). Source: results/muse-int/singleflight/grid.csv (muse-int).", top=0.9, bottom=0.22)


def fig12_singleflight_kv():
    # grid.csv, prefix 16384: global_gb (gpu_bytes_in_use / 1e9) and global_saved_gb (bytes_saved_by_sharing / 1e9), global pool
    use = [0.22, 0.232, 0.273, 0.327, 0.436, 0.654]
    saved = [0.218, 1.745, 6.979, 13.959, 27.917, 55.835]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    w = 0.36
    for i in range(len(SF_N)):
        ax.bar(i - w / 2 - 0.02, use[i], w, color=BLUE, zorder=3)
        ax.bar(i + w / 2 + 0.02, saved[i], w, color="white", edgecolor=AQUA, hatch="///", linewidth=1.2, zorder=3)
        ax.text(i - w / 2 - 0.02, use[i] + 0.8, f"{use[i]:.2f}", ha="center", fontsize=8.6)
        ax.text(i + w / 2 + 0.02, saved[i] + 0.8, f"{saved[i]:.1f}" if saved[i] >= 1 else f"{saved[i]:.2f}", ha="center", fontsize=8.6)
    ax.text(1.3, 40, "256 agents: 0.65 GB allocated,\n55.8 GB not allocated\n(98.8 % of the logical bytes shared)", fontsize=9, va="center")
    ax.set_ylim(0, 62)
    ax.set_xticks(range(len(SF_N)))
    ax.set_xticklabels([str(v) for v in SF_N])
    ax.set_xlabel("agents holding the same 16,384-token prefix")
    ax.set_ylabel("GB (1e9 bytes), global K/V pool")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE), Rectangle((0, 0), 1, 1, fc="white", ec=AQUA, hatch="///", lw=1.2)],
              labels=["in use on the GPU (gpu_bytes_in_use)", "saved by sharing: referenced again, not allocated (bytes_saved_by_sharing)"],
              loc="upper left", fontsize=8.8)
    finish(fig, "fig12_singleflight_kv.png",
           "Figure 12. Global K/V pool at a 16K common prefix: in use vs saved by sharing (MEASURED counters)",
           "One run per cell. Pool counters of the single-flight run while all contexts are live (13 global layers, whole context; pages of 64 positions shared by reference).\n"
           "'Saved' is the pool's own counter of references beyond the first, not a measured uncached allocation: the uncached run was executed at 1 agent only.\n"
           "Local pool (39 window layers) at 256 agents: 1.39 GB in use, 20.3 GB saved. Greedy, hot GPU.\nSource: results/muse-int/singleflight/grid.csv (muse-int).",
           top=0.9, bottom=0.22)


def fig13_singleflight_dedup():
    # dedup ratio = 1 - evaluated / submitted, computed here from the two grid.csv columns (ARITHMETIC on MEASURED counters)
    series = [(32768, "32,768", VIOLET), (16384, "16,384", YELLOW), (8192, "8,192", AQUA), (3160, "3,160 (harness prompt)", ORANGE),
              (2048, "2,048", BLUE)]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    xs = list(range(1, len(SF_N)))
    ends = {}
    for p, name, c in series:
        r = [100.0 * (1 - e / s) for e, s in zip(SF_EVALUATED[p], SF_SUBMITTED[p])]
        ax.plot(xs, r[1:], "-o", color=c, lw=2, ms=6)
        ends[p] = (name, r)
    # direct labels at the right end, spread so that they do not touch
    ypos = {32768: 100.75, 16384: 99.75, 8192: 98.75, 3160: 97.6, 2048: 96.45}
    for p, (name, r) in ends.items():
        ax.text(5.1, ypos[p], f"{name}: {r[5]:.1f} %", va="center", fontsize=8.8)
    for p, dy in ((32768, 9), (2048, -15)):
        r = ends[p][1]
        for i in (1, 2, 3):
            ax.annotate(f"{r[i]:.1f}", (i, r[i]), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.2)
    ax.text(5.1, 101.75, "common prefix, tokens: share at 256 agents", fontsize=8.4, color=INK2, va="center")
    ax.text(1.05, 82.3, "1 agent: 0 % in every row (nothing to share);\n8 agents: 84.8 / 85.7 / 86.8 / 87.2 / 87.3 %", fontsize=8.4, color=INK2, va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in SF_N[1:]])
    ax.set_xlim(0.55, 6.75)
    ax.set_ylim(81, 102.5)
    ax.set_yticks([82, 84, 86, 88, 90, 92, 94, 96, 98, 100])
    ax.set_xlabel("agents started at the same instant")
    ax.set_ylabel("prompt rows NOT evaluated, % of submitted\n(axis starts at 81 %)")
    finish(fig, "fig13_singleflight_dedup.png",
           "Figure 13. Start-up prefill removed by single flight, by prefix length and agents (MEASURED counts)",
           "One run per cell. 1 - evaluated / submitted prompt rows of the run with HOUSHO_PREFIX_WAIT=1 (ARITHMETIC on two MEASURED counters). Each context adds 64..68 own\n"
           "prompt tokens to the common prefix. 30 cells, prefix evaluated exactly once in each; greedy; hot GPU (83 C at the end of every block).\n"
           "Replies equal to the uncached run: all contexts where it ran in full, else the first 8 (3,160; 2K) / 4 (8K) / 2 (16K) / 1 (32K) contexts.\n"
           "Source: results/muse-int/singleflight/grid.csv (muse-int).", top=0.9, bottom=0.21)


def fig14_graph_decision():
    # INT/graph/README.md table, column "most a graph could gain ms (% of step)" = direct step - step launched as one graph
    # (cool GPU 54-70 C, 1,410 MHz, 31 steps per decode cell; logs INT/slot_logs/3zzb1_int_graph_probe.sh.log,
    #  3zzb2a_int_graph_probe_stream.sh.log, 3zzb2b_int_graph_probe_pass3.sh.log)
    cells = ["decode\n1 row", "decode\n8 rows", "decode\n32 rows", "decode\n128 rows", "prefill chunk\n1,024 rows"]
    c2k = [4.9, 4.4, 2.1, 0.7, 0.0]   # context 2K; prefill: chunk at 2K-8K
    c8k = [4.6, 4.0, 1.9, 0.5, 0.0]   # context 8K; prefill: chunk at 8K-10K
    ms2k = ["1.17 ms", "1.18 ms", "1.2 ms", "0.8 ms", "0"]
    ms8k = ["1.21 ms", "1.23 ms", "1.2 ms", "0.7 ms", "0"]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    w = 0.36
    for i in range(len(cells)):
        ax.bar(i - w / 2 - 0.02, c2k[i], w, color=BLUE, zorder=3)
        ax.bar(i + w / 2 + 0.02, c8k[i], w, color=ORANGE, zorder=3)
        for x, v, ms, tc in ((i - w / 2 - 0.02, c2k[i], ms2k[i], "white"), (i + w / 2 + 0.02, c8k[i], ms8k[i], INK)):
            if v >= 1.5:   # label inside the bar, so that nothing touches the threshold line
                ax.text(x, v - 0.1, f"{v:.1f} %\n{ms}", ha="center", va="top", fontsize=8.3, color=tc, zorder=4)
            else:
                ax.text(x, v + 0.1, f"{v:.1f} %\n{ms}" if v else "0 %", ha="center", va="bottom", fontsize=8.3)
    ax.axhline(5.0, color=INK, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.text(4.55, 5.1, "registered rule: build if >= ~5 % at real batch sizes (or dominant at 1-8 rows)", fontsize=8.6, ha="right", va="bottom")
    ax.text(2.42, 3.6, "one decode step = 1,099 kernel launches + 3 memcpys\n(prefill chunk: 1,087 + 4), no synchronisation inside\nthe step. "
                      "Host time of the launches is 6.5-7.8 % of\na decode step, but it overlaps the GPU's work:\nthe bars are what a graph could remove.",
            fontsize=8.4, color=INK2, va="center")
    ax.set_ylim(0, 7.2)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(cells)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylabel("upper bound of the gain, % of the step time")
    ax.set_xlabel("rows in the step")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE), Rectangle((0, 0), 1, 1, fc=ORANGE)],
              labels=["context 2K (prefill: chunk at 2K-8K)", "context 8K (prefill: chunk at 8K-10K)"], loc="upper left", fontsize=8.8)
    finish(fig, "fig14_graph_decision.png",
           "Figure 14. CUDA graph for the Muse step, not built: upper bound of the gain per step (MEASURED, one run)",
           "Bar = (direct step - the same step launched as one graph, launch to done) / direct step; still contains the readback a graph does not remove, and "
           "excludes the 0.5 ms a new\ninstantiation costs whenever the row count, grid dimensions or kernel variant change. "
           "Cool GPU (54-70 C, 1,410 MHz), 31 steps per decode cell. Decision: not built.\nSource: results/muse-int/graph/README.md (muse-int).",
           top=0.9, bottom=0.2)

# ---------------------------------------------------------------------------------------------------------------
# COOPERATIVE multi-agent workload (benchmarks/coop/PROTOCOL.md on muse-int). NOT Terminal-Bench: never plotted with it.
# Every value below is copied from results/coop/summary.csv (muse-int, commit 932f90c), one row per cell, ONE run per cell:
#   key   (arm, common_tokens, children, private_tokens)
#   value (prompt_rows_evaluated, all_started_s, wall_s_per_completed, dedup_ratio, tok_s_wall, wall_s)
# Slot logs of the independent / fork cells: results/muse-int/slot_logs/3zzb6, 3zzb7, 3zzb7a, 3zzb8, 3zzb9 (muse-int).
# completed = success = children and errors = 0 in all 34 rows of the file.
COOP = {
    ("independent", 2048, 8, 128): (18058, 10.97, 2.528, 0, 98.16, 20.22),
    ("fork", 2048, 8, 128): (3730, 2.457, 1.529, 0.7935, 187.4, 12.23),
    ("auto", 2048, 8, 128): (3730, 2.393, 1.522, 0.7935, 188.3, 12.17),
    ("independent", 2048, 32, 128): (72241, 52.16, 2.187, 0, 94.1, 69.97),
    ("fork", 2048, 32, 128): (8785, 6.155, 0.9746, 0.8784, 293.1, 31.19),
    ("auto", 2048, 32, 128): (8785, 6.03, 0.9753, 0.8784, 292.9, 31.21),
    ("independent", 2048, 64, 128): (144511, 139.1, 2.552, 0, 79.84, 163.3),
    ("fork", 2048, 64, 128): (15551, 10.99, 0.6628, 0.8924, 462.4, 42.42),
    ("auto", 2048, 64, 128): (15551, 15.66, 0.8449, 0.8924, 362.7, 54.07),
    ("independent", 2048, 32, 512): (84529, 57.77, 2.323, 0, 82.61, 74.34),
    ("fork", 2048, 32, 512): (21073, 15.05, 1.137, 0.7508, 233.2, 36.4),
    ("independent", 2048, 32, 2048): (133679, 141.8, 4.821, 0, 35.88, 154.3),
    ("fork", 2048, 32, 2048): (70223, 70.04, 3.262, 0.4748, 80.22, 104.4),
    ("independent", 8192, 8, 128): (67210, 79.1, 11.23, 0, 19.42, 89.87),
    ("fork", 8192, 8, 128): (9874, 10.18, 2.88, 0.8531, 101.5, 23.04),
    ("auto", 8192, 8, 128): (9874, 12.1, 3.185, 0.8531, 91.81, 25.48),
    ("independent", 8192, 32, 128): (268849, 314.7, 10.36, 0, 17.71, 331.5),
    ("fork", 8192, 32, 128): (14929, 19.46, 1.597, 0.9445, 171.7, 51.11),
    ("auto", 8192, 32, 128): (14929, 21.26, 1.653, 0.9445, 165.9, 52.91),
    ("fork", 8192, 64, 128): (21695, 27.72, 1.101, 0.9597, 269.2, 70.47),
    ("independent", 8192, 32, 512): (281137, 338.9, 10.89, 0, 15.39, 348.6),
    ("fork", 8192, 32, 512): (27217, 39.32, 2.106, 0.9032, 117.6, 67.38),
    ("independent", 8192, 32, 2048): (330287, 411, 13.15, 0, 13.43, 420.8),
    ("fork", 8192, 32, 2048): (76367, 106.2, 4.278, 0.7688, 56, 136.9),
    ("fork", 16384, 8, 128): (18066, 25.92, 5.068, 0.8639, 50.83, 40.55),
    ("fork", 16384, 32, 128): (23121, 36.7, 2.199, 0.9565, 127.6, 70.37),
    ("fork", 16384, 64, 128): (29887, 46.88, 1.518, 0.9719, 194.6, 97.15),
    ("fork", 16384, 32, 512): (35409, 58.04, 3.075, 0.9348, 91.3, 98.39),
    ("fork", 16384, 32, 2048): (84559, 145.5, 5.52, 0.8573, 42.64, 176.6),
    ("fork", 32768, 8, 128): (34450, 60.99, 10.14, 0.8694, 28.45, 81.09),
    ("fork", 32768, 32, 128): (39505, 74.79, 3.686, 0.9626, 80.62, 118),
    ("fork", 32768, 64, 128): (46271, 90.51, 2.465, 0.9781, 127.9, 157.7),
    ("fork", 32768, 32, 512): (51793, 104.8, 4.547, 0.9515, 56.54, 145.5),
    ("fork", 32768, 32, 2048): (100943, 228.2, 8.416, 0.9096, 28.17, 269.3),
}
# the nine cells in which the independent arm AND the fork arm were both run (automatic sharing: the five at 128 private tokens)
COOP_BOTH = [(2048, 8, 128), (2048, 32, 128), (2048, 64, 128), (8192, 8, 128), (8192, 32, 128),
             (2048, 32, 512), (2048, 32, 2048), (8192, 32, 512), (8192, 32, 2048)]
COOP_ARMS = [("independent", "independent start", ORANGE), ("fork", "preload and fork", BLUE),
             ("auto", "automatic sharing (declared prefix + single flight, no parent)", AQUA)]
COOP_COND = ("COOPERATIVE workload on one repository (llama.cpp at a pinned commit, 64 fixed assignments), NOT Terminal-Bench. Muse Glimmer 1.5 30B Q4_K, ring on, 48 GiB pool,\n"
             "sampling 1.0 / 0.95 / 64, at most 1,024 generated tokens. ONE run per cell on a HOT GPU, thermal state not controlled across arms (independent and fork slot logs:\n"
             "84-85 C, clock 675-1,275 MHz during the cells; no slot log of the automatic-sharing runs is committed).\n")
COOP_SRC = "Source: results/coop/summary.csv (muse-int); protocol benchmarks/coop/PROTOCOL.md."


def _coop_label(c):
    L, n, p = c
    return f"{L // 1024}K x {n}\n{p:,} private"


def _coop_grouped(ax, col, fmt, ratio):
    """Grouped bars over COOP_BOTH for column col of COOP; a bar exists only where the cell was run."""
    w = 0.27
    for i, c in enumerate(COOP_BOTH):
        for j, (arm, _, colr) in enumerate(COOP_ARMS):
            v = COOP.get((arm,) + c)
            if v is None:
                continue
            x = i + (j - 1) * w
            ax.bar(x, v[col], w - 0.03, color=colr, zorder=3)
            ax.text(x, v[col] * 1.07, fmt(v[col]), ha="center", va="bottom", fontsize=7.3, rotation=90 if fmt(v[col]).count(",") else 0)
        if ratio:
            a, b = COOP[("independent",) + c][col], COOP[("fork",) + c][col]
            ax.text(i, ratio, f"{a / b:.1f}x", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.axvline(4.5, ymax=0.8, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(-1.2, ratio, "independent /\nfork:", fontsize=8, color=INK2, ha="left", va="center")
    ax.set_xticks(range(len(COOP_BOTH)))
    ax.set_xticklabels([_coop_label(c) for c in COOP_BOTH], fontsize=8.6)
    ax.set_xlim(-1.25, len(COOP_BOTH) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=c) for _, _, c in COOP_ARMS], labels=[n for _, n, _ in COOP_ARMS],
              loc="upper left", fontsize=8.6, ncol=3, columnspacing=1.4, handlelength=1.2)


def fig15_coop_wall():
    # column 2 = wall_s_per_completed = wall_s of the whole cell / completed assignments (coop_bench.cpp: `wall / completed`)
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    _coop_grouped(ax, 2, lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}", ratio=34)
    ax.set_yscale("log")
    ax.set_ylim(0.4, 90)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("cell: common tokens x workers, private tokens per worker")
    ax.set_ylabel("wall seconds per completed assignment (log scale)")
    finish(fig, "fig15_coop_wall.png",
           "Figure 15. Cooperative workload: wall time per assignment, by arm (MEASURED, one run per cell, hot)",
           COOP_COND + "Bar = wall time of the whole cell (fork: preload included) / completed assignments; not a mean of per-worker times. All workers succeeded in every cell (8/8, 32/32, 64/64).\n"
           "Bold = independent / fork, ARITHMETIC on two MEASURED values. Automatic sharing was run at 128 private tokens only. " + COOP_SRC,
           top=0.92, bottom=0.255, left=0.07, right=0.985)


def fig16_coop_rows():
    # column 0 = prompt_rows_evaluated (scheduler counter prefill_tokens of the cell)
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    _coop_grouped(ax, 0, lambda v: f"{v:,}", ratio=2.6e6)
    ax.set_yscale("log")
    ax.set_ylim(1.5e3, 7e6)
    ax.set_xlabel("cell: common tokens x workers, private tokens per worker")
    ax.set_ylabel("prompt rows (tokens) evaluated by the GPU, whole cell (log scale)")
    finish(fig, "fig16_coop_rows.png",
           "Figure 16. Cooperative workload: prompt rows evaluated, by arm (MEASURED counters, one run per cell)",
           COOP_COND + "Row counter of the scheduler over the cell. Independent start evaluates the common material once per worker; preload and fork once per cell.\n"
           "Automatic sharing evaluated exactly the rows of preload and fork in the five cells where it was run (128 private tokens). Bold = independent / fork (ARITHMETIC).\n" + COOP_SRC,
           top=0.92, bottom=0.265, left=0.08, right=0.985)


COOP_L = [(32768, "32K common", VIOLET), (16384, "16K common", YELLOW), (8192, "8K common", AQUA), (2048, "2K common", BLUE)]


def fig17_coop_dedup():
    # column 3 = dedup_ratio = 1 - prompt rows evaluated / logical prompt tokens, fork arm, 32 workers
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ps = [128, 512, 2048]
    for L, name, c in COOP_L:
        r = [COOP[("fork", L, 32, p)][3] for p in ps]
        ax.plot(range(3), r, "-o", color=c, lw=2, ms=6)
        ax.text(2.07, r[2], f"{name}: {r[2]:.2f}", va="center", fontsize=8.8)
        # labels at 128 lie on top of each other for 8K-32K (0.944 / 0.957 / 0.963): listed in the note instead
        if L == 2048:
            ax.annotate(f"{r[0]:.2f}", (0, r[0]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.3)
        if L != 16384:   # 0.93 of 16K would sit between two lines 0.02 apart: in the note
            ax.annotate(f"{r[1]:.2f}", (1, r[1]), textcoords="offset points", xytext=(0, 8 if L == 32768 else -15), ha="center", fontsize=8.3)
    ax.text(0.05, 1.005, "at 128 private tokens: 0.96 (32K), 0.96 (16K), 0.94 (8K), 0.88 (2K); at 512: 0.95, 0.93, 0.90, 0.75", fontsize=8.3, color=INK2, va="center")
    ax.text(0.05, 0.52, "2K common: 0.88 -> 0.75 -> 0.47\nthe private part is evaluated by every worker,\nso the shareable fraction shrinks as it grows", fontsize=8.6, color=INK2, va="center")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["128", "512", "2,048"])
    ax.set_xlim(-0.2, 2.75)
    ax.set_ylim(0.4, 1.03)
    ax.set_xlabel("private context per worker, tokens (not shared; category axis)")
    ax.set_ylabel("dedup ratio = 1 - rows evaluated / logical prompt tokens\n(axis starts at 0.4)")
    finish(fig, "fig17_coop_dedup.png",
           "Figure 17. Cooperative workload: dedup ratio against private-context length, 32 workers (MEASURED counters)",
           COOP_COND + "Preload-and-fork arm, 32 workers; a ratio of row counters, so it does not depend on the thermal state. Independent start has ratio 0 by construction.\n"
           "On INDEPENDENT Terminal-Bench tasks the same ratio was 0.11 (16 agents, context budget 48,000; docs/muse-glimmer-status.md section 5): a different workload, not drawn here.\n" + COOP_SRC,
           top=0.9, bottom=0.26)


def fig18_coop_start():
    # column 1 = all_started_s = maximum TTFT of the cell from the start of the run, the preload included; 128 private tokens
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ns = [8, 32, 64]
    for L, name, c in COOP_L:
        y = [COOP[("fork", L, n, 128)][1] for n in ns]
        ax.plot(range(3), y, "-o", color=c, lw=2, ms=6, zorder=3)
        ax.text(2.07, y[2], f"{name}, fork: {y[2]:.1f} s", va="center", fontsize=8.6)
        for i in (0, 1):
            ax.annotate(f"{y[i]:.1f}", (i, y[i]), textcoords="offset points", xytext=(0, 7 if (L, i) == (32768, 1) else -14), ha="center", fontsize=8.0)
        ind = [(i, COOP[("independent", L, n, 128)][1]) for i, n in enumerate(ns) if ("independent", L, n, 128) in COOP]
        if ind:
            ax.plot([i for i, _ in ind], [v for _, v in ind], ls=(0, (4, 3)), marker="s", color=c, lw=1.4, ms=7, mfc="white", mew=1.6, zorder=3)
            for i, v in ind:
                right = (L, i) == (2048, 1)   # 52.2 would sit on the 32K line: label it to the right of its marker
                ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(9, -5) if right else (0, 8), ha="left" if right else "center", fontsize=8.0)
            i, v = ind[-1]
            ax.text(i + 0.07, v, f"{name}, independent" if L == 2048 else f"  {name}, independent\n  (64 workers not run)",
                    va="center", fontsize=8.6)
    ax.text(0.02, 620, "squares, dashed: independent start (run at 2K x 8 / 32 / 64 and 8K x 8 / 32 only)\ncircles, solid: preload and fork (preload included)",
            fontsize=8.4, color=INK2, va="center")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 1000)
    ax.set_yticks([2, 5, 10, 20, 50, 100, 200, 500])
    ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200", "500"])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["8", "32", "64"])
    ax.set_xlim(-0.2, 2.95)
    ax.set_xlabel("workers (category axis); 128 private tokens per worker")
    ax.set_ylabel("seconds until every worker has its first token (log scale)")
    finish(fig, "fig18_coop_start.png",
           "Figure 18. Cooperative workload: time until all workers started (MEASURED, one run per cell, hot)",
           COOP_COND + "Maximum time to first token of the cell, from the start of the run (fork: the parent's preload of 1.2 / 8.1-9.8 / 22-24 / 57-59 s at 2K / 8K / 16K / 32K included).\n"
           "The independent arm was NOT run at 16K and 32K, nor at 8K x 64: nothing is drawn or estimated there.\n" + COOP_SRC,
           top=0.9, bottom=0.26)


if __name__ == "__main__":
    fig1_architecture()
    fig2_layers()
    fig3_linears()
    fig4_decode()
    fig5_prefill()
    fig6_ring()
    fig7_agents()
    fig8_time_budget()
    fig9_validation()
    fig10_singleflight_startup()
    fig11_singleflight_rows()
    fig12_singleflight_kv()
    fig13_singleflight_dedup()
    fig14_graph_decision()
    fig15_coop_wall()
    fig16_coop_rows()
    fig17_coop_dedup()
    fig18_coop_start()
