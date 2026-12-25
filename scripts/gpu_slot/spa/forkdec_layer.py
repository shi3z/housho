#!/usr/bin/env python3
"""One global layer, decode rows of forked agents (all share the prefix): table from a muse_attn_spa_bench log.
   forkdec_layer.py LOG   -> markdown: time and K/V bytes requested for fast, tc ungrouped, tc grouped"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from summary import cells, f, cur, cur_bytes
rows = {}
for d in cells(sys.argv[1]):
    if d.get("sec") != "grid" or d["share"] != "100": continue
    B, P, S = int(d["B"]), int(d["prefix"]), int(d["suffix"])
    if B in (8, 32, 64) and S in (512, 2048, 8192): rows[(P, S, B)] = d
print("| prefix | private | forks | fast us | tc us | tc grouped us | fast / tc | grouped / ungrouped speed | MB requested: fast | tc | tc grouped | distinct MB | shared prefix K+V per layer, MB | gpu |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for (P, S, B), d in sorted(rows.items()):
    c, tn, tg = cur(d), f(d, "tcn1_us"), f(d, "tc1_us")
    pos = int(d["pos_rows"])
    print("| %d | %d | %d | %.0f%s | %.0f | %.0f | %.2f | %.2f | %.0f | %.0f | %.0f | %.0f | %.1f | %s |" % (
        P, S, B, c, "" if d["fits272"] == "1" else " s", tn, tg, c / tn, tn / tg, cur_bytes(d) / 1e6, pos * 1024 / 1e6, int(d["tc1_loaded"]) * 1024 / 1e6,
        int(d["pos_unique"]) * 1024 / 1e6, P * 1024 / 1e6, d["gpu"].replace("_", " ")[:12]))
