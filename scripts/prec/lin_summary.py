#!/usr/bin/env python3
"""Summary tables of lin_stages.py (stdout, markdown).  python3 lin_summary.py stages.json"""
import json
import sys

import numpy as np

o = json.load(open(sys.argv[1]))
L = o["layers"]
P = ["q", "k", "v", "gate", "o", "ffn_gate", "ffn_up", "ffn_down"]
ST = ["weight_form", "act_f16", "f32_arith", "mma_real", "tc_total", "scalar_total"]
print(f"layers {L[0]['layer']}..{L[-1]['layer']} ({len(L)}); rows per layer: {len(o['groups']['control'])} control, {len(o['groups']['problem'])} problem positions")
print("\nRelative RMS of each stage's loss (difference / RMS of the exact output row), control positions: median over layers [max over layers @layer]")
print("| product | weight form | float16 activations | float32 accumulation | real mma vs ideal | Tensor-Core total | scalar kernel total | TC total: p99.9 / max of |d|/RMS (worst layer) | problem / control (TC total, median) |")
print("|---|---|---|---|---|---|---|---|---|")
for p in P:
    cells = []
    for st in ST:
        v = np.array([l["products"][p]["control"][st][0] for l in L])
        cells.append(f"{np.median(v):.1e} [{v.max():.1e} @{L[int(v.argmax())]['layer']}]")
    t999 = max(l["products"][p]["control"]["tc_total"][2] for l in L)
    tmax = np.array([l["products"][p]["control"]["tc_total"][3] for l in L])
    ratio = np.median([l["products"][p]["problem"]["tc_total"][0] / l["products"][p]["control"]["tc_total"][0] for l in L])
    print(f"| {p} | " + " | ".join(cells) + f" | {t999:.1e} / {tmax.max():.1e} (@{L[int(tmax.argmax())]['layer']}) | {ratio:.2f} |")
print("\nInput activations of the products (all probe rows): median over layers [max @layer]")
print("| input (products) | max abs value | max / RMS of a row (median row) | share of the rounding-error energy from the 8 largest elements (median row) | elements below the float16 normal range | bit-equal outputs emulation vs GPU |")
print("|---|---|---|---|---|---|")
for name, ps in (("h1: normed residual (q, k, v, gate)", ["q", "k", "v", "gate"]), ("att: gated attention output (o)", ["o"]), ("h2: normed residual (ffn gate, up)", ["ffn_gate", "ffn_up"]),
                 ("ff: SiLU(gate) x up (ffn down)", ["ffn_down"])):
    mx = np.array([l["products"][ps[0]]["input"]["max_abs"] for l in L])
    mr = np.array([l["products"][ps[0]]["input"]["max_over_rms"][0] for l in L])
    sub = np.array([l["products"][ps[0]]["input"]["below_f16_normal"] for l in L])
    sh = {p: np.array([l["products"][p]["input"]["top8_share_of_rounding_energy"][0] for l in L]) for p in ps}
    be = {p: np.median([l["products"][p]["bit_equal_y3_y4"] for l in L]) for p in ps}
    print(f"| {name} | {np.median(mx):.3g} [{mx.max():.4g} @{L[int(mx.argmax())]['layer']}] | {np.median(mr):.1f} [{mr.max():.1f} @{L[int(mr.argmax())]['layer']}] | "
          + ", ".join(f"{p} {np.median(v):.2f} [{v.max():.2f}]" for p, v in sh.items()) + f" | {np.median(sub):.1e} [{sub.max():.1e}] | " + ", ".join(f"{p} {100 * v:.0f} %" for p, v in be.items()) + " |")
print("\nTensor-Core total relative RMS by layer (control positions), x 1e-4:")
print("| layer | " + " | ".join(P) + " | max abs h1 | max/RMS h1 |")
print("|---|" + "---|" * (len(P) + 2))
for l in L:
    if l["layer"] % 4 == 3 or l["layer"] in (0, 1, 2):
        print(f"| {l['layer']} | " + " | ".join(f"{l['products'][p]['control']['tc_total'][0] * 1e4:.2f}" for p in P) + f" | {l['products']['q']['input']['max_abs']:.4g} | {l['products']['q']['input']['max_over_rms'][0]:.1f} |")
