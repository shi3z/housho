#!/usr/bin/env python3
"""Muse Glimmer precision diagnosis: why one position amplifies a K/V rounding error. For a layer and a position,
from the exact pass's dumps (muse_diag_factors.py --dump): the attention of every query head with float32 K/V and
with float16 K/V (the SAME inputs otherwise, so this is the error the layer itself injects, not what it inherits),
per head the error of the head's output relative to the whole attention output, the entropy and the largest weights.

  CUDA_VISIBLE_DEVICES= python3 -I muse_diag_attn_probe.py <model.gguf> <dump_dir> <study_tools_dir> <layer> <pos> [<pos> ...]
"""
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

path, D, tools = sys.argv[1:4]
layer = int(sys.argv[4])
poss = [int(x) for x in sys.argv[5:]]
sys.path.insert(0, tools)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

torch.set_num_threads(4)
torch.set_grad_enabled(False)
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
p = f"blk.{layer}."
is_swa = layer % 4 != 3
x = torch.from_numpy(np.fromfile(os.path.join(D, f"L{layer - 1}.xf.f32"), np.float32).reshape(-1, R.D))
T = x.shape[0]
K = torch.from_numpy(np.fromfile(os.path.join(D, f"L{layer}.k.f32"), np.float32).reshape(T, R.N_KV, R.HD))
V = torch.from_numpy(np.fromfile(os.path.join(D, f"L{layer}.v.f32"), np.float32).reshape(T, R.N_KV, R.HD))
Wq = R.dequant_q4k(ts[p + "attn_q.weight"]).T
Wg = R.dequant_q4k(ts[p + "attn_gate.weight"]).T
gq = R.f32(ts[p + "attn_q_norm.weight"])
print(f"layer {layer} ({'sliding window' if is_swa else 'global'}); q-norm gain {float(gq.mean()):.3f}; |q| = {float(gq.mean()) * math.sqrt(R.HD):.1f}, so a score moves by |q| * (error of the K direction)")
for pos in poss:
    h = R.rms(x[pos:pos + 1], R.EPS) * R.f32(ts[p + "attn_norm.weight"])
    q = R.rms((h @ Wq).view(1, R.N_HEAD, R.HD), R.EPS) * gq
    if is_swa:
        q = R.rope_interleaved(q, torch.tensor([pos]))
    gate = torch.sigmoid(h @ Wg).view(R.N_HEAD, R.HD)
    lo = max(0, pos - R.WINDOW + 1) if is_swa else 0
    outs = {}
    info = []
    for name, kk, vv in (("f32", K, V), ("k16", K.half().float(), V), ("v16", K, V.half().float()), ("kv16", K.half().float(), V.half().float())):
        a = torch.empty(R.N_HEAD, R.HD, dtype=torch.float64)
        for hh in range(R.N_HEAD):
            kvh = hh // (R.N_HEAD // R.N_KV)
            sc = (kk[lo:pos + 1, kvh].double() @ q[0, hh].double()) / math.sqrt(R.HD)
            w = torch.softmax(sc, 0)
            a[hh] = (w[:, None] * vv[lo:pos + 1, kvh].double()).sum(0) * gate[hh].double()
            if name in ("f32", "k16"):
                top = torch.topk(w, 3)
                info.append((name, hh, float(-(w * torch.log(w.clamp_min(1e-300))).sum()), [(int(i) + lo, float(v)) for v, i in zip(top.values, top.indices)], sc))
        outs[name] = a
    ref = outs["f32"]
    tot = float(ref.pow(2).sum().sqrt())
    print(f"position {pos}: attention over {pos - lo + 1} positions; |gated attention output| {tot:.4f}")
    for name in ("k16", "v16", "kv16"):
        e = (outs[name] - ref).pow(2).sum(-1).sqrt() / tot
        print(f"   {name}: error injected by this layer alone, relative to the whole output: {float((outs[name] - ref).pow(2).sum().sqrt()) / tot:.2e}; per head: largest {float(e.max()):.2e} (head {int(e.argmax())}), median {float(e.median()):.2e}")
    e = (outs["k16"] - ref).pow(2).sum(-1).sqrt() / tot
    for hh in torch.argsort(-e)[:3].tolist():
        f = [i for i in info if i[0] == "f32" and i[1] == hh][0]
        k = [i for i in info if i[0] == "k16" and i[1] == hh][0]
        dsc = (k[4] - f[4]).abs()
        kvh = hh // (R.N_HEAD // R.N_KV)
        (p1, w1), (p2, w2) = f[3][0], f[3][1]
        dv = float(((V[p1, kvh] - V[p2, kvh]) * gate[hh]).double().pow(2).sum().sqrt())
        print(f"   head {hh}: share of the output norm {float(ref[hh].pow(2).sum().sqrt()) / tot:.3f}; entropy {f[2]:.3f} nats; top weights float32 K " + ", ".join(f"{a}:{b:.4f}" for a, b in f[3])
              + " | float16 K " + ", ".join(f"{a}:{b:.4f}" for a, b in k[3]) + f"; score error by the K rounding: RMS {float(dsc.pow(2).mean().sqrt()):.2e} max {float(dsc.max()):.2e};"
              f" |gate * (V[{p1}] - V[{p2}])| / |output| = {dv / tot:.2f}")
