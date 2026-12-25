#!/usr/bin/env python3
"""Summary of scripts/gpu_slot/spa/muse_trace.py (trace.json or trace.partial.json): local (first-appearance) against
chained (accumulated) relative error per layer at chosen positions.  python3 trace_summary.py trace.json [pos,pos,...]"""
import json
import sys

o = json.load(open(sys.argv[1]))
POS = o["positions"]
want = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else POS[:7]
ix = [POS.index(p) for p in want]
print("positions", want)
print("relative error x1e-4. local = GPU output against the exact layer on the GPU's OWN input (error created in this layer); chained = against the exact pass")
print("| layer | local, all positions: k v att store xa xf | local att at positions | local store (float16 K/V cast effect on att) at positions | local xf at positions | chained xf at positions |")
print("|---|---|---|---|---|---|")
for r in o["layers"]:
    loc = r["local"]
    f = lambda key, src: " ".join(f"{r[src][key][i] * 1e4:.1f}" for i in ix)
    print(f"| {r['layer']}{'g' if r['kind'] == 'global' else ''} | " + " ".join(f"{loc[k][2] * 1e4:.2f}" for k in ("k", "v", "att", "store", "xa", "xf")) + f" | {f('att', 'local_pos')} | {f('store', 'local_pos')} | {f('xf', 'local_pos')} | {f('xf', 'chained_pos')} |")
if "logits" in o:
    print("\nlogits of the propagated states against the exact pass (reference top-20 ids): mean / max @position / flips")
    for n, v in o["logits"].items():
        print(f"  {n:10s} mean {v['mean']:.5f} max {v['max']:.4f} @{v['max_pos']} flips {[(t, round(m, 3)) for t, m in v['flips']]} at positions {[round(x, 3) for x in v['at_positions'][:7]]}")
