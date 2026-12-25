#!/usr/bin/env python3
"""Summary of sens.py: error gain (relative error / eps) per layer and trajectory.  python3 sens_summary.py out.npz positions.txt"""
import sys

import numpy as np

z = np.load(sys.argv[1])
groups = {ln.split()[0]: [int(v) for v in ln.split()[1].split(",")] for ln in open(sys.argv[2]) if ln.strip()}
prob = groups["problem"]
eps, start, half = float(z["eps"]), int(z["start"]), int(z["half"])
VAR = [str(v) for v in z["variants"]]
print(f"noise of relative size {eps:g} on the residual after layer {start}; gain = relative error / eps after each layer; 'half': noise on positions < {half} only")
print("| layer | " + " | ".join(f"{v}: median / p99 / max / positions with gain > 10" for v in VAR) + " | full at " + ",".join(map(str, prob)) + " | probs (softmax held) at the same | half: median over positions >= half |")
print("|---|" + "---|" * (len(VAR) + 3))
for il in range(start + 1, 52):
    g = {v: z[f"{v}_xf"][il] / eps for v in VAR}
    if not g["full"].any():
        break
    cells = [f"{np.median(g[v]):.2f} / {np.quantile(g[v], 0.99):.1f} / {g[v].max():.0f} / {(g[v] > 10).sum()}" for v in VAR]
    print(f"| {il}{'g' if il % 4 == 3 else ''} | " + " | ".join(cells) + " | " + " ".join(f"{g['full'][p]:.0f}" for p in prob) + " | " + " ".join(f"{g['probs'][p]:.1f}" for p in prob)
          + f" | {np.median(g['half'][half:]):.2f} (max {g['half'][half:].max():.0f}) |")
