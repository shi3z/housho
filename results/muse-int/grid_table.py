#!/usr/bin/env python3
"""Markdown tables from the logs of tests/muse_grid.cpp (results/muse-int/slot_logs/3*_int_grid_*.log, 38_int_sustain64).
usage: grid_table.py <log> [more logs]"""
import re, sys
num = r"([0-9.]+)"
pat = re.compile(r"^(decode|prefill|t )\s*(.*?)\s+wall\s+" + num + r" ms =\s+" + num + r" tok/s \| linears\s+" + num + r"\s+attn global\s+" + num + r"\s+attn local\s+" + num +
                 r"\s+Q norm\(\+RoPE\) g\s+" + num + r" l\s+" + num + r"\s+K norm\(\+RoPE\)\+KV write g\s+" + num + r" l\s+" + num + r"\s+RMSNorm\s+" + num + r"\s+f16 prep\s+" + num +
                 r"\s+SiLU\s+" + num + r"\s+embed\s+" + num + r"\s+head\+argmax\s+" + num + r"\s+host/launch/sync\s+" + num + r" \| (\d+), (\d+) MHz, (\d+) MiB -> (\d+), (\d+) MHz, (\d+) MiB")
print("| cell | ms/step | tok/s | linears | attn global | attn local | QK norm + RoPE + KV write | RMSNorm | f16 prep + SiLU | head | host/launch | C before->after | MHz before->after | MiB |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|")
for f in sys.argv[1:]:
    for line in open(f):
        m = pat.match(line)
        if not m: continue
        g = m.groups(); v = [float(x) for x in g[2:17]]
        name = (g[0] + " " + g[1]).replace("  ", " ").strip()
        print(f"| {name} | {v[0]:.1f} | {v[1]:.0f} | {v[2]:.1f} | {v[3]:.1f} | {v[4]:.1f} | {v[5] + v[6] + v[7] + v[8]:.1f} | {v[9]:.1f} | {v[10] + v[11]:.1f} | {v[13]:.1f} | {v[14]:.1f} | {g[17]}->{g[20]} | {g[18]}->{g[21]} | {g[22]} |")
