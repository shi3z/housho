#!/usr/bin/env python3
"""Muse Glimmer precision diagnosis on the CPU: one teacher-forced pass of reference B (the study's torch_ref.py,
float32, exact) and, beside it in the same process, variants that each change ONE precision choice (or a stated
combination). Diagnostic only: nothing here is used by the engine.

  CUDA_VISIBLE_DEVICES= python3 -I muse_diag_factors.py <model.gguf> <ids.txt> <out_dir> <study_tools_dir>
        [--threads 8] [--variants a,b,...] [--dump] [--special 1882,1420,...]

Variants (name: what differs from the exact pass):
  exact       nothing (reference B)
  kv16        K (after norm and rotation) and V rounded to float16 in every layer (what MuseGpu stores)
  k16, v16    only K / only V rounded to float16
  kv16g       float16 K/V in the 13 global layers (l % 4 == 3) only
  kv16l       float16 K/V in the 39 sliding-window layers only
  act16       every activation row that enters a weight matrix rounded to float16 (K/V float32)
  act16kv16   both
  rope64      rotation angle, sine and cosine in float64 (reference B: float32 angle)
  kv16s       K/V rounded to float16 on another grid (x * 1.5 rounded, / 1.5): a second, equally valid float16 engine
  kvm14, kvm17  K/V rounded to 14 / 17 significant bits (float16 has 11)
  kv16t       as kv16s with the factor 1.25 (a third float16 engine)
  candidate storage formats of the same 16 bits per element (not in the engine; measured here before any proposal):
  kvi16       K and V as int16 with one scale per (position, K/V head): round(x / max|x| * 32767)
  kvi16b, kvi16c  the same with 29491 / 26214 levels (other grids: the spread of the maximum between realisations)
  ki16, vi16  only K / only V as scaled int16, the other float32

Output in <out_dir>:
  variants.txt                    the variant names in order
  top_ids.i32, top_vals.f32       [variant][T][20] own top-20 of every position
  at_ref.f32                      [variant][T][20] the variant's logits at the exact pass's top-20 ids
  special.txt, special_logits.f32 positions and [variant][n_special][n_vocab] all logits there
  ref_stats.f32                   [T][3] of the exact pass: entropy (nats), largest logit, logsumexp
  err.f32                         [variant][layer][3][T] relative L2 error against the exact pass, per position, of
                                  0 the gated attention output (4,096), 1 the residual after the attention branch,
                                  2 the residual after the feed-forward branch
  norms.f32                       [layer][6][T] of the exact pass: RMS of 0 attention-branch output before its norm,
                                  1 feed-forward output before its norm, 2 residual after the layer, 3 max |V|,
                                  4 max |K|, 5 RMS of the gated attention output
  f16.txt                         per layer: counts of K and V elements a float16 cast overflows (> 65,504), makes
                                  subnormal (< 2^-14) or flushes to zero (< 2^-25), and the largest |K|, |V|
  --dump: L<k>.att.f32 [T][4096], L<k>.xa.f32, L<k>.xf.f32 [T][6656], L<k>.k.f32, L<k>.v.f32 [T][256] of the exact pass
"""
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

args = sys.argv[1:]
path, ids_path, out_dir, tools_dir = args[:4]
opt = {"--threads": "8", "--variants": "exact,kv16,k16,v16,kv16g,kv16l,act16,act16kv16,rope64,kv16s,kvm14,kvm17", "--special": ""}
dump = "--dump" in args
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402  (the study's reference: dequantisation, rms, constants)
from gguf import GGUFReader  # noqa: E402

N_LAYER, D, N_HEAD, N_KV, HD, WINDOW = R.N_LAYER, R.D, R.N_HEAD, R.N_KV, R.HD, R.WINDOW
EPS, POST_EPS = R.EPS, R.POST_EPS
names = opt["--variants"].split(",")
assert names[0] == "exact"


def bits(x, m):
    mant, ex = torch.frexp(x)
    return torch.ldexp(torch.round(mant * (1 << m)) / (1 << m), ex)


def h16(x):
    return x.half().float()


def i16(x, levels=32767.0):
    s = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / levels
    return torch.round(x / s) * s


def kv_round(name, is_swa, k, v):
    if name == "kv16t":
        return h16(k * 1.25) / 1.25, h16(v * 1.25) / 1.25
    if name in ("kvi16", "kvi16b", "kvi16c"):
        lv = {"kvi16": 32767.0, "kvi16b": 29491.0, "kvi16c": 26214.0}[name]
        return i16(k, lv), i16(v, lv)
    if name == "ki16":
        return i16(k), v
    if name == "vi16":
        return k, i16(v)
    if name in ("kv16", "act16kv16") or (name == "kv16g" and not is_swa) or (name == "kv16l" and is_swa):
        return h16(k), h16(v)
    if name == "k16":
        return h16(k), v
    if name == "v16":
        return k, h16(v)
    if name == "kv16s":
        return h16(k * 1.5) / 1.5, h16(v * 1.5) / 1.5
    if name == "kvm14":
        return bits(k, 14), bits(v, 14)
    if name == "kvm17":
        return bits(k, 17), bits(v, 17)
    return k, v


def rope(name, x, pos):
    if name != "rope64":
        return R.rope_interleaved(x, pos)
    inv = torch.tensor([500000.0 ** (-2.0 * i / HD) for i in range(HD // 2)], dtype=torch.float64)
    ang = pos.double()[:, None] * inv[None, :]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., 0::2].double(), x[..., 1::2].double()
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2).float()


def rel(a, b):
    return ((a - b).double().pow(2).sum(-1) / b.double().pow(2).sum(-1).clamp_min(1e-300)).sqrt().float()


def main():
    torch.set_num_threads(int(opt["--threads"]))
    torch.set_grad_enabled(False)
    os.makedirs(out_dir, exist_ok=True)
    ids = [int(v) for v in open(ids_path).read().split()]
    T, NV = len(ids), len(names)
    special = [int(s) for s in opt["--special"].split(",") if s] or [0, T - 1]
    r = GGUFReader(path, "r")
    ts = {t.name: t for t in r.tensors}
    logit_scale = float(r.fields["muse-glimmer.logit_scale"].parts[-1][0])
    softcap = float(r.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
    t0 = time.time()
    te = ts["token_embd.weight"]
    raw = np.asarray(te.data).reshape(202048, -1)

    class Rows:
        def __init__(self, data, shape):
            self.data, self.shape = data, shape
    uniq = sorted(set(ids))
    emb = R.dequant_q4k(Rows(np.ascontiguousarray(raw[uniq]), (D, len(uniq))))
    x0 = R.rms(emb[[uniq.index(i) for i in ids]], EPS)
    xs = [x0.clone() for _ in names]

    pos = torch.arange(T)
    delta = pos[:, None] - pos[None, :]
    mask_full = torch.where(delta >= 0, 0.0, float("-inf"))
    mask_swa = torch.where((delta >= 0) & (delta < WINDOW), 0.0, float("-inf"))
    scale = 1.0 / math.sqrt(HD)
    err = np.zeros((NV, N_LAYER, 3, T), dtype=np.float32)
    norms = np.zeros((N_LAYER, 6, T), dtype=np.float32)
    f16 = open(os.path.join(out_dir, "f16.txt"), "w")
    f16.write("layer kind K>65504 K_subnormal K_zero maxK V>65504 V_subnormal V_zero maxV n_elements\n")

    for il in range(N_LAYER):
        p = f"blk.{il}."
        is_swa = (il % 4) != 3
        W = {n: R.dequant_q4k(ts[p + n + ".weight"]).T.contiguous() for n in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
        G = {n: R.f32(ts[p + n + ".weight"]) for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")}
        ex = {}
        for vi, name in enumerate(names):
            a16 = name in ("act16", "act16kv16")
            act = h16 if a16 else (lambda z: z)
            x = xs[vi]
            h = act(R.rms(x, EPS) * G["attn_norm"])
            q = (h @ W["attn_q"]).view(T, N_HEAD, HD)
            k = (h @ W["attn_k"]).view(T, N_KV, HD)
            v = (h @ W["attn_v"]).view(T, N_KV, HD)
            q = R.rms(q, EPS) * G["attn_q_norm"]
            k = R.rms(k, EPS) * G["attn_k_norm"]
            if is_swa:
                q, k = rope(name, q, pos), rope(name, k, pos)
            if vi == 0:
                def cnt(z):
                    az = z.abs()
                    return int((az > 65504).sum()), int(((az < 2.0 ** -14) & (az >= 2.0 ** -25)).sum()), int(((az < 2.0 ** -25) & (az > 0)).sum()), float(az.max())
                ck, cv = cnt(k), cnt(v)
                f16.write(f"{il} {'local' if is_swa else 'global'} {ck[0]} {ck[1]} {ck[2]} {ck[3]:.6g} {cv[0]} {cv[1]} {cv[2]} {cv[3]:.6g} {k.numel()}\n")
                f16.flush()
                norms[il, 3] = v.abs().amax(dim=(1, 2)).numpy()
                norms[il, 4] = k.abs().amax(dim=(1, 2)).numpy()
                if dump:
                    k.numpy().tofile(os.path.join(out_dir, f"L{il}.k.f32"))
                    v.numpy().tofile(os.path.join(out_dir, f"L{il}.v.f32"))
            k, v = kv_round(name, is_swa, k, v)
            rep = N_HEAD // N_KV
            a = torch.empty((T, N_HEAD, HD))
            mask = mask_swa if is_swa else mask_full
            for kvh in range(N_KV):      # one K/V head at a time: 16 query heads, [16, T, T]
                att = torch.matmul(q[:, kvh * rep:(kvh + 1) * rep].permute(1, 0, 2), k[:, kvh].T) * scale
                att = torch.softmax(att + mask, dim=-1)
                a[:, kvh * rep:(kvh + 1) * rep] = torch.matmul(att, v[:, kvh]).permute(1, 0, 2)
                del att
            a = a.reshape(T, N_HEAD * HD) * torch.sigmoid(h @ W["attn_gate"])
            o = act(a) @ W["attn_output"]
            xa = x + R.rms(o, POST_EPS) * G["post_attention_norm"]
            h = act(R.rms(xa, EPS) * G["ffn_norm"])
            g = torch.nn.functional.silu(h @ W["ffn_gate"])
            g = g * (h @ W["ffn_up"])
            f = act(g) @ W["ffn_down"]
            del g
            xf = xa + R.rms(f, POST_EPS) * G["post_ffw_norm"]
            xs[vi] = xf
            if vi == 0:
                ex = {"a": a, "xa": xa, "xf": xf}
                norms[il, 0] = o.pow(2).mean(-1).sqrt().numpy()
                norms[il, 1] = f.pow(2).mean(-1).sqrt().numpy()
                norms[il, 2] = xf.pow(2).mean(-1).sqrt().numpy()
                norms[il, 5] = a.pow(2).mean(-1).sqrt().numpy()
                if dump:
                    a.numpy().tofile(os.path.join(out_dir, f"L{il}.att.f32"))
                    xa.numpy().tofile(os.path.join(out_dir, f"L{il}.xa.f32"))
                    xf.numpy().tofile(os.path.join(out_dir, f"L{il}.xf.f32"))
            else:
                err[vi, il, 0] = rel(a, ex["a"]).numpy()
                err[vi, il, 1] = rel(xa, ex["xa"]).numpy()
                err[vi, il, 2] = rel(xf, ex["xf"]).numpy()
            del a, o, f, h, q, k, v
        del W, ex
        np.save(os.path.join(out_dir, "err.partial.npy"), err[:, :il + 1])
        line = " ".join(f"{names[vi]}={float(np.sqrt((err[vi, il, 2] ** 2).mean())):.2e}/{float(err[vi, il, 2].max()):.2e}" for vi in range(1, NV))
        print(f"layer {il} ({'swa' if is_swa else 'global'}) t={time.time() - t0:.0f}s  rel err after ffn rms/max: {line}", file=sys.stderr, flush=True)

    f16.close()
    err.tofile(os.path.join(out_dir, "err.f32"))
    norms.tofile(os.path.join(out_dir, "norms.f32"))
    w_out = R.dequant_q4k(ts["output.weight"]).T.contiguous()
    g_out = R.f32(ts["output_norm.weight"])
    top_ids = np.zeros((NV, T, 20), dtype=np.int32)
    top_vals = np.zeros((NV, T, 20), dtype=np.float32)
    at_ref = np.zeros((NV, T, 20), dtype=np.float32)
    sp = np.zeros((NV, len(special), w_out.shape[1]), dtype=np.float32)
    ref_stats = np.zeros((T, 3), dtype=np.float32)
    for vi, name in enumerate(names):
        y = R.rms(xs[vi], EPS) * g_out
        if name in ("act16", "act16kv16"):
            y = h16(y)
        for b in range(0, T, 256):
            lg = torch.tanh((y[b:b + 256] @ w_out) * logit_scale / softcap) * softcap
            val, idx = torch.topk(lg, 20, dim=-1)
            top_ids[vi, b:b + 256], top_vals[vi, b:b + 256] = idx.numpy(), val.numpy()
            at_ref[vi, b:b + 256] = torch.gather(lg, 1, torch.from_numpy(top_ids[0, b:b + 256].astype(np.int64))).numpy()
            for si, s in enumerate(special):
                if b <= s < b + 256:
                    sp[vi, si] = lg[s - b].numpy()
            if vi == 0:
                lse = torch.logsumexp(lg.double(), dim=-1)
                pr = torch.softmax(lg.double(), dim=-1)
                ref_stats[b:b + 256, 0] = (-(pr * (lg.double() - lse[:, None])).sum(-1)).float().numpy()
                ref_stats[b:b + 256, 1] = val[:, 0].numpy()
                ref_stats[b:b + 256, 2] = lse.float().numpy()
        print(f"logits of {name} done, t={time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    top_ids.tofile(os.path.join(out_dir, "top_ids.i32"))
    top_vals.tofile(os.path.join(out_dir, "top_vals.f32"))
    at_ref.tofile(os.path.join(out_dir, "at_ref.f32"))
    sp.tofile(os.path.join(out_dir, "special_logits.f32"))
    ref_stats.tofile(os.path.join(out_dir, "ref_stats.f32"))
    open(os.path.join(out_dir, "special.txt"), "w").write(" ".join(str(s) for s in special) + "\n")
    open(os.path.join(out_dir, "variants.txt"), "w").write(" ".join(names) + "\n")
    print(f"total {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
