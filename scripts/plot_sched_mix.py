#!/usr/bin/env python3
"""Load test (tests/bench_sched_mix.cpp): runs.txt -> summary.csv and a PNG of generated tokens per second.

usage: plot_sched_mix.py <dir with runs.txt> [out.png]"""
import csv, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1].rstrip("/")
rows = []
for line in open(f"{d}/runs.txt"):
    if "RESULT" not in line: continue
    name, rest = line.split(": RESULT ", 1)
    row = {"setting": name}
    rest = re.sub(r"throttled_samples (\d+)/(\d+)", r"throttled_samples \1 gpu_samples \2", rest)
    for key, sub in (("per_agent_tok_s", "per_agent_tok_s_"), ("decode_step_ms", "decode_step_ms_"), ("temp_c", "temp_c_")):
        m = re.search(key + r"((?: (?:mean|min|max|p50|p95|p99) [\d.]+)+)", rest)
        if m:
            for k, v in re.findall(r"(mean|min|max|p50|p95|p99) ([\d.]+)", m.group(1)): row[sub + k] = float(v)
            rest = rest.replace(m.group(0), "")
    for k, v in re.findall(r"([a-z_]+) ([\d.]+)", rest): row[k] = float(v)
    rows.append(row)
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(f"{d}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
out = sys.argv[2] if len(sys.argv) > 2 else f"{d}/generated_tok_s.png"
fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.4), dpi=150)
names = [r["setting"] for r in rows][::-1]
vals = [r["generated_tok_s"] for r in rows][::-1]
ax.barh(names, vals, color="#2a78d6", height=0.6)
for y, v in enumerate(vals): ax.text(v + max(vals) * 0.01, y, f"{v:.1f}", va="center", fontsize=9, color="#1f2430")
ax.set_xlabel("Generated tokens per second, all agents (17 agents, measured window)")
ax.set_title("Prompt/generation load test on the scheduler", loc="left", fontsize=11)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e3e6ea", linewidth=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(out)
print(out)
