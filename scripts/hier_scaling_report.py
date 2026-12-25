#!/usr/bin/env python3
"""Hierarchical prefix scaling (benchmarks/coop/PROTOCOL.md addendum 4): per-run JSON files of hier_bench ->
results/coop/hier_runs.csv (one row per run), results/coop/hier_main.csv (main conditions: mean, min, max over the
repetitions) and PNG figures. Aggregates only; cooperative workload, not Terminal-Bench.

usage: hier_scaling_report.py <raw dir with *.json and *.gpu.csv> <out dir for the csv files> <figure dir>
"""
import csv
import glob
import json
import os
import re
import sys

raw, out_dir, fig_dir = sys.argv[1], sys.argv[2], sys.argv[3]
ARMS = ["hier", "auto", "flat", "uncached"]
ORDER = ARMS + ["autolcp"]
COLOR = {"hier": "#257de0", "auto": "#f47230", "flat": "#00b894", "uncached": "#f2a600"}   # default categorical slots 1-4
NAME = {"hier": "hierarchical (fork of fork)", "auto": "automatic (one boundary)", "flat": "flat (level 1 shared)", "uncached": "uncached"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

runs = []
for f in sorted(glob.glob(raw + "/*.json")):
    j = json.load(open(f))
    if j.get("mode") != "tree":
        continue
    tag = os.path.basename(f)[:-5]
    m = re.match(r"[ra](\d)_(.*)", tag)
    r = {"tag": tag, "rep": int(m.group(1)) if m else 0, "cell": re.sub(r"_(hier|auto|flat|uncached|autolcp)\d?(_diag)?$", r"\2", m.group(2) if m else tag), "arm": "autolcp" if "autolcp" in tag else j["arm"],
         "levels": "+".join(str(x) for x in j["levels"]), "branch": "x".join(str(x) for x in j["branch"]), "depth": j["depth"], "workers": j["workers"],
         "private_tokens": j["private_tokens"], "path_tokens": sum(j["levels"])}
    for k in ("logical_prompt_tokens", "prompt_rows_evaluated", "dedup_ratio", "preload_s", "fork_s", "release_s", "all_started_s", "wall_s", "generated", "completed", "errors",
              "done_p50_s", "done_p95_s", "own_p50_s", "own_p95_s", "kv_positions_used", "forks", "replies_hash"):
        r[k] = j.get(k, "")
    for pool in ("global", "local"):
        p = j.get("kv", {}).get(pool, {})
        r[pool + "_gb_in_use"] = p.get("gpu_bytes_in_use", 0) / 1e9 if p else ""
        r[pool + "_gb_saved"] = p.get("bytes_saved_by_sharing", 0) / 1e9 if p else ""
        r[pool + "_share_ratio"] = p.get("share_ratio", "") if p else ""
    # Global and Local K/V are separate columns, and neither is total VRAM: the pools are allocated in full at start
    # (HOUSHO_NATIVE_KV_GIB), so nvidia-smi shows weights + pools + work space whatever the pools hold.
    if r["global_gb_in_use"] != "" and r["local_gb_in_use"] != "":
        r["kv_gb_in_use_global_plus_local"] = r["global_gb_in_use"] + r["local_gb_in_use"]
    r["pool_back"] = j.get("kv_free_back", "")
    r["gen_tok_s_wall"] = j.get("tok_s_wall", "")              # generated tokens / wall (prefill included): not a decode speed
    if j.get("wall_s", 0) > j.get("all_started_s", 0) > 0:      # arithmetic: tokens / time after the last worker started
        r["gen_tok_s_after_all_started"] = j["generated"] / (j["wall_s"] - j["all_started_s"])
    q = sorted(w.get("queue_s", 0.0) for w in j.get("workers_detail", []))
    if q:
        r.update(queue_mean_s=sum(q) / len(q), queue_p50_s=q[len(q) // 2], queue_p95_s=q[min(len(q) - 1, int(0.95 * len(q)))], queue_max_s=q[-1])
    # first token of a worker counted from the start of the run (its submission time + its own time to the first token)
    t = sorted(w["done_s"] - w["own_s"] + w["ttft_s"] for w in j.get("workers_detail", []) if "ttft_s" in w)
    if t:
        r.update(ttft_from_start_mean_s=sum(t) / len(t), ttft_from_start_p50_s=t[len(t) // 2], ttft_from_start_p95_s=t[min(len(t) - 1, int(0.95 * len(t)))])
    # management cost: time spent on forks, releases, parking snapshots and planning passes (scheduler thread, host side)
    for k in ("snapshot_copy_s", "step_plan_s", "prefix_miss_late_rows", "prefix_miss_concurrent_rows", "prefix_miss_overlap_rows", "prefix_miss_evicted_rows", "prefix_miss_gaveup_rows", "prefix_miss_short_rows"):
        r[k] = j.get(k, "")
    for k in ("prefix_waits", "prefix_wait_hits", "prefix_auto_waits", "prefix_auto_parks", "prefix_wait_timeouts", "prefix_wait_handovers", "snapshot_evictions", "prefix_wait_s", "prefix_wait_max_s"):
        r[k] = j.get(k, "")
    g = f[:-5] + ".gpu.csv"
    if os.path.exists(g):
        rows = [[x.strip() for x in l.split(",")] for l in open(g) if l.count(",") >= 5]
        load = [x for x in rows if float(x[4]) >= 50] or rows
        if load:
            r.update(temp_start_c=float(rows[0][1]), temp_max_c=max(float(x[1]) for x in load), clock_mean_mhz=sum(float(x[2]) for x in load) / len(load),
                     clock_min_mhz=min(float(x[2]) for x in load), power_mean_w=sum(float(x[3]) for x in load) / len(load), throttle=" ".join(sorted(set(x[5] for x in load))))
            v = [float(x[6]) for x in rows if len(x) > 6]       # (samplers before 2026-12-26 did not record memory.used)
            if v:
                r["vram_peak_mib_nvidia_smi"] = max(v)
    runs.append(r)
if not runs:
    sys.exit("no tree runs in " + raw)
cols = []
for r in runs:
    cols += [c for c in r if c not in cols]
fmt = lambda x: f"{x:.5g}" if isinstance(x, float) else str(x)
with open(out_dir + "/hier_runs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in sorted(runs, key=lambda r: (r["cell"], ORDER.index(r["arm"]), r["rep"])):
        w.writerow([fmt(r.get(c, "")) for c in cols])

main = {}
for r in runs:
    if r["rep"]:
        main.setdefault((r["cell"], r["arm"]), []).append(r)
metrics = ["wall_s", "preload_s", "fork_s", "release_s", "all_started_s", "done_p50_s", "done_p95_s", "prompt_rows_evaluated", "generated", "global_gb_in_use", "local_gb_in_use", "vram_peak_mib_nvidia_smi", "queue_mean_s", "queue_p95_s", "gen_tok_s_wall", "gen_tok_s_after_all_started", "clock_mean_mhz", "temp_max_c", "power_mean_w"]
with open(out_dir + "/hier_main.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cell", "arm", "repetitions", "hashes_equal_across_arms"] + [f"{m}_{s}" for m in metrics for s in ("mean", "min", "max")])
    for (cell, arm), rs in sorted(main.items(), key=lambda kv: (kv[0][0], ORDER.index(kv[0][1]))):
        same = len({r["replies_hash"] for (c2, a2), rr in main.items() if c2 == cell for r in rr}) == 1
        row = [cell, arm, len(rs), "yes" if same else "no"]
        for m in metrics:
            v = [float(r[m]) for r in rs if r.get(m, "") != ""]
            row += [fmt(sum(v) / len(v)), fmt(min(v)), fmt(max(v))] if v else ["", "", ""]
        w.writerow(row)

# ---- figures -------------------------------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160})
os.makedirs(fig_dir, exist_ok=True)

def stat(cell, arm, m):
    v = [float(r[m]) for r in main.get((cell, arm), []) if r.get(m, "") != ""]
    return (sum(v) / len(v), min(v), max(v), len(v)) if v else None

def save(fig, name, note):
    fig.text(0.0, -0.06, note, fontsize=7.5, color=INK2, ha="left", va="top", wrap=True)
    fig.savefig(os.path.join(fig_dir, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(fig_dir, name))

NOTE = "HOUSHO, Muse Glimmer 1.5 30B Q4_K, one A100. Cooperative workload (not Terminal-Bench); development measurement."

# 1: centre cell, wall by arm (mean of the repetitions, range as a whisker)
arms = [a for a in ARMS if stat("centre", a, "wall_s")]
if arms:
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    for i, a in enumerate(arms):
        mean, lo, hi, n = stat("centre", a, "wall_s")
        ax.barh(i, mean, height=0.55, color=COLOR[a], edgecolor="white", linewidth=2)
        ax.plot([lo, hi], [i, i], color=INK, linewidth=1.2)
        rows = stat("centre", a, "prompt_rows_evaluated")[0]
        ax.text(hi + 8, i, f"{mean:.1f} s  ({lo:.1f}-{hi:.1f}, n={n});  {rows:,.0f} prompt rows", va="center", fontsize=9)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([NAME[a] for a in arms], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(stat("centre", a, "wall_s")[2] for a in arms) * 2.3)
    ax.set_xlabel("wall time until all 32 workers have finished (s)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Three-level prefix (2K system + 8K project + 2 groups x 4K), 32 workers: wall time by sharing arm", fontsize=10, loc="left")
    save(fig, "hier_centre_wall.png", NOTE + " Bars: mean; line: min-max over the repetitions. Equal replies in all arms.")

def single(pred):
    d = {}
    for r in runs:
        k = pred(r)
        if k is not None:
            d.setdefault((r["arm"], k), []).append(r)
    return d

def line_fig(d, metric, xlabel, ylabel, title, name, log=True, note_extra=""):
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for a in ARMS:
        pts = sorted((k, sum(float(r[metric]) for r in rs) / len(rs)) for (arm, k), rs in d.items() if arm == a and rs[0].get(metric, "") != "")
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[a], linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=NAME[a])
        ax.annotate(f"{pts[-1][1]:,.3g}", (pts[-1][0], pts[-1][1]), textcoords="offset points", xytext=(7, 0), va="center", fontsize=8.5, color=INK)
    if log:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    xs = sorted({k for (_, k) in d})
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:,}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(title, fontsize=10, loc="left")
    ax.margins(x=0.12)
    save(fig, name, NOTE + note_extra)

centre = lambda r: r["levels"] == "2048+8192+4096" and r["branch"] == "1x1x2" and r["private_tokens"] == 0
byN = single(lambda r: r["workers"] if centre(r) else None)
line_fig(byN, "wall_s", "workers", "wall time until all workers have finished (s, log)", "Workers 8-256 on the three-level prefix: wall time", "hier_workers_wall.png",
         note_extra=" N = 32 and 128: mean of 3 runs; others one run. Not run: flat above 64, uncached above 32.")
line_fig(byN, "prompt_rows_evaluated", "workers", "prompt rows the GPU evaluated (log)", "Workers 8-256 on the three-level prefix: prompt rows evaluated", "hier_workers_rows.png")
line_fig(byN, "global_gb_in_use", "workers", "K/V of the global layers in use (GB, log)", "Workers 8-256 on the three-level prefix: K/V memory in use", "hier_workers_kv.png")

# depth: one chain of equal levels, 14,336 tokens per path, 32 workers, hier arm
depth = sorted((r["depth"], r) for r in runs if r["arm"] == "hier" and r["branch"] == "1" and r["workers"] == 32 and r["path_tokens"] in (14336,))
if depth:
    ds = sorted({d for d, _ in depth})
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, d in enumerate(ds):
        rs = [r for dd, r in depth if dd == d]
        pre = sum(float(r["preload_s"]) for r in rs) / len(rs)
        wall = sum(float(r["wall_s"]) for r in rs) / len(rs)
        ax.bar(i - 0.2, pre, width=0.38, color="#84b9f3", edgecolor="white", linewidth=2, label="evaluating the levels (preload)" if i == 0 else None)
        ax.bar(i + 0.2, wall, width=0.38, color="#1b64be", edgecolor="white", linewidth=2, label="wall, all 32 workers finished" if i == 0 else None)
        ax.text(i - 0.2, pre + 0.6, f"{pre:.1f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, wall + 0.6, f"{wall:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_xlabel("depth: number of levels the same 14,336 common tokens are split into (one chain)")
    ax.set_ylabel("seconds")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.16))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.set_title("Cost of depth (fork of a fork ... of a fork), hierarchical arm, 32 workers", fontsize=10, loc="left", pad=28)
    save(fig, "hier_depth.png", NOTE + " Depth 1 and 8: mean of 3 runs; 2, 3, 4: one run.")
print("runs", len(runs), "main cells", len(main))
