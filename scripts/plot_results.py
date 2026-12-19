#!/usr/bin/env python3
"""Draws the README figures from the benchmark records in results/. Every number plotted is read from a file
written by bench_scaling or bench_swe; nothing is computed from assumptions."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

# categorical slots of a validated palette (fixed order), text and grid inks
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    rows = [json.loads(l) for l in open(path) if l.startswith("{")]
    best = {}
    for r in rows:                       # several repeats: keep the median by steady throughput
        best.setdefault(r["agents"], []).append(r)
    out = []
    for n in sorted(best):
        v = sorted(best[n], key=lambda r: r["steady_tok_s"])
        out.append(v[len(v) // 2])
    return out


def line(ax, rows, key, color, label, dy=0, **kw):
    if not rows:
        return
    x = [r["agents"] for r in rows]
    y = [r[key] for r in rows]
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.2, **kw)
    ax.annotate(label, (x[-1], y[-1]), xytext=(8, dy), textcoords="offset points", color=INK, va="center", fontsize=9)


def agents_axis(ax, rows):
    ax.set_xscale("log", base=2)
    ticks = [r["agents"] for r in rows]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("concurrent agents")
    ax.minorticks_off()


def fig_scaling():
    j8, stock = load("scaling_fork_j8.jsonl"), load("scaling_fork_stock.jsonl")
    if not j8:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    line(ax, stock, "steady_tok_s", ORANGE, "stock backend", dy=-8)
    line(ax, j8, "steady_tok_s", BLUE, "with tile-width patch", dy=8)
    ax.axhline(400, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("target: 400 tok/s (not reached)", (1, 400), xytext=(0, 5), textcoords="offset points", color=MUTED, fontsize=9)
    agents_axis(ax, j8)
    ax.set_ylim(0, 440)
    ax.set_xlim(0.9, j8[-1]["agents"] * 2.6)
    ax.set_ylabel("generated tokens per second, all agents")
    ax.set_title("Aggregate decode throughput (steady state, GPU cooled before each run)")
    fig.savefig(os.path.join(OUT, "scaling.png"))
    plt.close(fig)


def fig_sharing():
    fork, snap, none = load("scaling_fork_j8.jsonl"), load("scaling_snapshot_j8.jsonl"), load("scaling_none_j8.jsonl")
    if not fork or not none:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, key, title, ylabel, scale in ((a, "e2e_tok_s", "End-to-end throughput (prompt time included)", "generated tokens per second", 1.0),
                                          (b, "ttft_ms_max", "Slowest agent's time to first token", "seconds", 1e-3)):
        for rows, color, label, dy in ((none, ORANGE, "no sharing", 0), (snap, AQUA, "prefix snapshot", -7), (fork, BLUE, "fork", 7)):
            rows = [dict(r, **{key: r[key] * scale}) for r in rows if r["agents"] <= none[-1]["agents"]]
            line(ax, rows, key, color, label, dy=dy)
        agents_axis(ax, none)
        ax.set_xlim(0.9, none[-1]["agents"] * 3.2)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    b.set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sharing.png"))
    plt.close(fig)


def fig_latency():
    j8 = load("scaling_fork_j8.jsonl")
    if not j8:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    line(a, j8, "per_agent_tok_s_p50", BLUE, "")
    a.set_title("Median speed of one agent")
    a.set_ylabel("tokens per second per agent")
    a.set_ylim(0, None)
    line(b, j8, "itl_ms_p50", BLUE, "median", dy=-6)
    line(b, j8, "itl_ms_p95", ORANGE, "95th percentile", dy=6)
    b.set_title("Time between tokens of one agent")
    b.set_ylabel("milliseconds")
    b.set_ylim(0, None)
    for ax in (a, b):
        agents_axis(ax, j8)
        ax.set_xlim(0.9, j8[-1]["agents"] * 2.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "latency.png"))
    plt.close(fig)


def fig_vram():
    rows = load("scaling_fork_j8.jsonl")
    if not rows:
        return
    gib = 1024.0 ** 3
    x = list(range(len(rows)))
    model = [r["memory_breakdown"].get("CUDA0.model", 0) / gib for r in rows]
    ctx = [r["memory_breakdown"].get("CUDA0.context", 0) / gib for r in rows]
    comp = [r["memory_breakdown"].get("CUDA0.compute", 0) / gib for r in rows]
    peak = [r["vram_peak_mib"] / 1024.0 for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    w = 0.62
    ax.bar(x, model, w, color=BLUE, edgecolor="white", linewidth=2, label="model weights")
    ax.bar(x, ctx, w, bottom=model, color=ORANGE, edgecolor="white", linewidth=2, label="sequences: attention KV, indexer, recurrent state")
    ax.bar(x, comp, w, bottom=[m + c for m, c in zip(model, ctx)], color=AQUA, edgecolor="white", linewidth=2, label="compute buffers")
    ax.scatter(x, peak, color=INK, marker="_", s=420, linewidths=2, zorder=3, label="peak process memory seen by NVML")
    ax.axhline(80, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("card: 80 GiB", (0, 80), xytext=(-18, 5), textcoords="offset points", color=MUTED, fontsize=9)
    for i, r in enumerate(rows):
        ax.annotate("%.1f" % ctx[i], (i, model[i] + ctx[i] / 2), ha="center", va="center", color="white", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["agents"]) for r in rows])
    ax.set_xlabel("concurrent agents (context sized for agents + snapshots, %d tokens each)" % (rows[-1]["n_ctx"] // max(1, rows[-1]["agents"] + 2)))
    ax.set_ylabel("GiB")
    ax.set_ylim(0, 92)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right", facecolor="white")
    ax.set_title("GPU memory by subsystem (backend accounting) and measured peak")
    fig.savefig(os.path.join(OUT, "vram.png"))
    plt.close(fig)


def fig_swe():
    path = os.path.join(RES, "swe", "swe_results.jsonl")
    if not os.path.exists(path):
        return
    rows = [json.loads(l) for l in open(path) if l.startswith("{")]
    rows = [r for r in rows if "condition" in r]
    names = {"A": "A long context", "B": "B short context", "C": "C agentic memory", "D": "D memory + Engramer", "E": "E multi-agent"}
    colors = {"A": BLUE, "B": ORANGE, "C": AQUA, "D": YELLOW, "E": MAGENTA}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    conds = sorted({r["condition"] for r in rows})
    ends = {}
    for c in conds:
        rs = sorted([r for r in rows if r["condition"] == c], key=lambda r: r["stage"])
        x = [r["stage"] for r in rs]
        y = [100.0 * r["passed"] / max(1, r["total"]) for r in rs]
        a.plot(x, y, color=colors[c], linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.2)
        ends[c] = (x[-1], y[-1])
    # direct labels, pushed apart where lines end together
    placed = []
    for c, (x, y) in sorted(ends.items(), key=lambda kv: -kv[1][1]):
        ly = y
        while any(abs(ly - p) < 6 for p in placed):
            ly -= 6
        placed.append(ly)
        a.annotate(names[c], (x, y), xytext=(x + 0.15, ly), textcoords="data", color=INK, va="center", fontsize=9)
    a.set_xlim(0.8, 8.6)
    a.set_xticks(range(1, 7))
    a.set_ylim(0, 105)
    a.set_xlabel("stage (hidden tests of all stages so far)")
    a.set_ylabel("hidden tests passed, %")
    a.set_title("Correctness as requirements accumulate")
    tok = [sum(r["generated_tokens"] for r in rows if r["condition"] == c) / 1000.0 for c in conds]
    bars = b.barh(range(len(conds)), tok, 0.6, color=[colors[c] for c in conds])
    for i, c in enumerate(conds):
        b.annotate("%.0fk" % tok[i], (tok[i], i), xytext=(5, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    b.set_yticks(range(len(conds)))
    b.set_yticklabels([names[c] for c in conds], color=INK)
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.set_xlabel("generated tokens over all stages, thousands")
    b.set_title("Tokens spent")
    b.set_xlim(0, max(tok) * 1.18)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "swe.png"))
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_scaling, fig_sharing, fig_latency, fig_vram, fig_swe):
        f()
    print("figures:", sorted(os.listdir(OUT)))
