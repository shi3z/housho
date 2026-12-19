#!/usr/bin/env python3
"""Turn the nsys kernel reports written by scripts/nsight_profile.sh into time per step by part of the model.

    nsight_categories.py <profile dir> [--csv out.csv]

Categories follow the kernels in src/native/cuda (name prefix -> part)."""
import csv
import glob
import os
import re
import sys

CATS = [  # first match wins
    ("moe_expert", "MoE expert up/gate/down"), ("moe_act", "MoE expert up/gate/down"), ("moe_reduce", "MoE weighted reduction"),
    ("moe_router", "MoE router and dispatch"), ("moe_topk", "MoE router and dispatch"), ("moe_group", "MoE router and dispatch"), ("k_ffn_out", "MoE weighted reduction"),
    ("k_gdn_update", "GDN recurrent update and output"), ("k_gdn_conv", "GDN projections"), ("k_gdn_gate", "GDN output gate"), ("k_l2", "GDN projections"),
    ("k_idx_score", "QSA indexer"), ("k_idx_select", "QSA top-k"), ("k_attn_scores", "Attention score"), ("k_attn_softmax", "Attention score"),
    ("k_attn_prep", "Attention score"), ("k_attn_out", "Attention weighted sum"), ("k_vis_all", "QSA top-k"),
    ("k_mix_norm", "Normalization"), ("k_mix_low", "Mixer projections (dense)"), ("k_mix_out", "Mixer projections (dense)"),
    ("q8_dense", "Dense projections (Q8)"), ("q6_dense", "Output projection (Q6)"), ("k_argmax", "Sampling"), ("k_candidates", "Sampling"),
    ("k_ple", "PLE"), ("k_embd", "Embedding"), ("k_embed", "Embedding"), ("k_take_rows", "Output projection (Q6)"),
    ("k_to_half", "Conversions"), ("to_half", "Conversions"), ("k_silu_mul", "Dense projections (Q8)"), ("k_combine", "Normalization"), ("k_dot", "GDN projections"),
    ("k_trivial_runs", "Other"),
]


def category(name):
    base = re.sub(r"^.*::", "", name.split("(")[0].strip())
    base = re.sub(r"<.*$", "", base)
    for prefix, cat in CATS:
        if base.startswith(prefix):
            return cat
    return "Other: " + base


def main():
    root = sys.argv[1]
    out_rows = []
    for d in sorted(glob.glob(os.path.join(root, "b*_c*")), key=lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))][::-1]):
        res = [l for l in open(os.path.join(d, "run.txt")) if l.startswith("RESULT")]
        if not res:
            continue
        f = res[0].split()
        b, c = int(f[2]), int(f[4])
        if "FAILED" in res[0]:
            print(f"batch {b:4d} context {c:6d}: {' '.join(f[5:])}")
            out_rows.append(dict(batch=b, context=c, part="FAILED: " + " ".join(f[6:]), ms_per_step="", launches_per_step=""))
            continue
        steps, ms = int(f[6]), float(f[8])
        cats, launches = {}, {}
        kp = os.path.join(d, "cuda_gpu_kern_sum.csv")
        if os.path.exists(kp) and os.path.getsize(kp):
            for r in csv.DictReader(open(kp)):
                cat = category(r["Name"])
                cats[cat] = cats.get(cat, 0) + float(r["Total Time (ns)"]) / 1e6 / steps
                launches[cat] = launches.get(cat, 0) + int(r["Instances"]) / steps
        gpu = sum(cats.values())
        print(f"batch {b:4d} context {c:6d}: {ms:8.2f} ms/step wall, {gpu:8.2f} ms kernels, {sum(launches.values()):7.0f} launches/step, {float(f[10]):7.1f} tok/s")
        for cat in sorted(cats, key=cats.get, reverse=True):
            print(f"      {cat:34s} {cats[cat]:8.3f} ms {100 * cats[cat] / max(gpu, 1e-9):5.1f}%  {launches[cat]:6.0f} launches")
            out_rows.append(dict(batch=b, context=c, part=cat, ms_per_step=round(cats[cat], 4), launches_per_step=round(launches[cat], 1)))
        out_rows.append(dict(batch=b, context=c, part="(wall)", ms_per_step=ms, launches_per_step=round(sum(launches.values()), 1)))
        mp = os.path.join(d, "cuda_gpu_mem_size_sum.csv")
        if os.path.exists(mp) and os.path.getsize(mp):
            for r in csv.DictReader(open(mp)):
                mb = float(r["Total (MB)"]) / steps
                print(f"      memcpy {r['Operation']:28s} {mb * 1024:9.1f} KiB/step, {int(r['Count']) / steps:5.1f} copies/step")
                out_rows.append(dict(batch=b, context=c, part="memcpy " + r["Operation"] + " KiB/step", ms_per_step=round(mb * 1024, 2), launches_per_step=round(int(r["Count"]) / steps, 1)))
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=["batch", "context", "part", "ms_per_step", "launches_per_step"])
            w.writeheader()
            w.writerows(out_rows)


if __name__ == "__main__":
    main()
