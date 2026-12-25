#!/usr/bin/env python3
"""Muse Glimmer precision study: reference B (tools/torch_ref.py, float32, CPU) with float16 rounding switched on at
chosen places. CPU only. With no switch the arithmetic is that of torch_ref.py (reference B) operation by operation.

  CUDA_VISIBLE_DEVICES= python3 -I emu.py <model.gguf> <ids.txt> <out_dir> <study_tools_dir> [--threads 8]
        [--act16 SPEC] [--k16 LAYERS] [--v16 LAYERS] [--keep N] [--sel p,p,...] [--layers-all 0|1]

  --act16 SPEC   products whose INPUT activations are rounded to float16 first (what the Tensor-Core kernels do):
                 comma list of class[@layers]; class in q,k,v,gate,o,fgate,fup,fdown,head or the groups
                 h1 (= q,k,v,gate), h2 (= fgate,fup), all; layers: ranges a-b joined by '+', default every layer.
                 Example: all            the Tensor-Core family everywhere
                          all,-fdown     everywhere except the input of the feed-forward down projection
                          h1@0-3+48-51   QKV/gate products of layers 0..3 and 48..51 only
                 A leading '-' removes a class (or class@layers) from what the earlier items selected.
  --k16/--v16    layers whose K / V rows are rounded to float16 before the attention ("all", "none", ranges)
  --keep N       rounding variant: the N largest-magnitude elements of every rounded row stay float32 (a split
                 representation of a few channels); 0 = off
  --bits N       significand bits of every rounding above (default 11 = float16; no exponent limits for other N):
                 the required-precision sweep
  --f64 1        the whole pass in float64 (weights, gains, RoPE angles, softmax): the yardstick for float32 passes;
                 final.f32 is that result rounded to float32
  --rope64 1     float32 pass with the RoPE angle, sine and cosine computed in float64 (as the engine does; the
                 reference computes pos * inv_freq in float32, an angle error that grows with the position)
  --rope MODE    float32 pass with another RoPE: ang64 (= --rope64 1) or full64 (angle AND rotation in float64 on
                 the float32 inputs, result rounded to float32: what the engine's k_qk_prep does)
  --kbits/--vbits N  significand bits of the K / V rounding of --k16 / --v16 (default: --bits; 8 = bfloat16,
                 11 = float16, 22 = two float16 terms)
  --kvq i16      the K / V rounding of --k16 / --v16 is a 16-bit fixed point per (position, K/V head): integers
                 n in [-32767, 32767] and a float16 scale s >= max|x| / 32767 (rounded up), value n * s in float32
  --stats 1      stats.json: per layer and tensor (inputs of the products, K and V rows) the share of the squared
                 norm held by the N largest elements of each row (mean over rows) and by the N channels with the
                 largest mean energy (the same channels at every position), N = 4, 16, 64, 256
  --sel          positions whose residual is saved after both branches of every layer (sel_xa.f32, sel_xf.f32:
                 [n_layer][n_sel][6656])
  --layers-all   1: the residual after every layer at every position (L<k>.xf.f32, 71 MB per layer at 2,675 tokens)
Output: <out_dir>/final.f32 ([T][6656], residual after the last layer), meta.json (switches; "head16" tells the
metric script to round the head's input), sel_*.f32.
"""
import json
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, ids_path, out_dir, tools_dir = args[:4]
opt = {"--threads": "8", "--act16": "", "--k16": "none", "--v16": "none", "--keep": "0", "--sel": "", "--layers-all": "0", "--bits": "11", "--f64": "0", "--rope64": "0", "--rope": "", "--kbits": "", "--vbits": "", "--stats": "0", "--kvq": ""}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

N_LAYER, D, N_HEAD, N_KV, HD, WINDOW = R.N_LAYER, R.D, R.N_HEAD, R.N_KV, R.HD, R.WINDOW
EPS, POST_EPS = R.EPS, R.POST_EPS
CLASSES = ["q", "k", "v", "gate", "o", "fgate", "fup", "fdown", "head"]
GROUPS = {"h1": ["q", "k", "v", "gate"], "h2": ["fgate", "fup"], "all": CLASSES}


def layer_set(s):
    if s in ("", "all"):
        return set(range(N_LAYER))
    if s == "none":
        return set()
    out = set()
    for part in s.split("+"):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def parse_act(spec):
    on = {c: set() for c in CLASSES}
    for item in [x for x in spec.split(",") if x]:
        neg = item.startswith("-")
        name, _, ls = item.lstrip("-").partition("@")
        for c in GROUPS.get(name, [name]):
            if c not in on:
                raise SystemExit("unknown class " + c)
            on[c] = on[c] - layer_set(ls) if neg else on[c] | layer_set(ls)
    return on


ACT = parse_act(opt["--act16"])
K16, V16 = layer_set(opt["--k16"]), layer_set(opt["--v16"])
KEEP = int(opt["--keep"])


BITS = int(opt["--bits"])


KBITS, VBITS = int(opt["--kbits"] or BITS), int(opt["--vbits"] or BITS)
if opt["--rope"] == "ang64":
    opt["--rope64"] = "1"


def rnd(x, BITS=BITS):
    """round to float16, or to BITS significand bits (round to nearest even)"""
    if BITS == 11:
        return x.half().float()
    m, e = torch.frexp(x.double())
    return torch.ldexp(torch.round(m * (1 << BITS)) / (1 << BITS), e).float()


def q_i16(x):
    """x: [T, heads, hd] float32 -> n * s, n = rint(x / s) int16, s = float16 >= max / 32767 per (T, head)"""
    mx = x.abs().amax(-1, keepdim=True).float()
    sf = mx / 32767.0
    h = sf.half()
    up = (h.view(torch.int16) + 1).view(torch.float16)       # the next float16 above (positive values)
    s = torch.where(h.float() < sf, up, h).float().clamp_min(1e-30)
    n = torch.round(x.float() / s).clamp(-32767, 32767)
    return (n * s).to(x.dtype)


STATS = {}


def stat(name, il, x):
    if opt["--stats"] != "1":
        return
    e = x.reshape(x.shape[0], -1).double() ** 2
    tot = e.sum(-1, keepdim=True).clamp_min(1e-300)
    col = e.sum(0)
    d = {}
    for n in (4, 16, 64, 256):
        if n >= e.shape[1]:
            continue
        d[f"row{n}"] = float((e.topk(n, dim=-1).values.sum(-1, keepdim=True) / tot).mean())
        d[f"fix{n}"] = float(col.topk(n).values.sum() / col.sum())
    d["max_over_rms"] = float((e.max(-1).values / (tot[:, 0] / e.shape[1])).sqrt().mean())
    STATS.setdefault(name, {})[il] = d


def r16(x, cls, il):
    """the input of product class cls in layer il, rounded to float16 if switched on"""
    if il not in ACT[cls]:
        return x
    y = rnd(x)
    if KEEP > 0:
        idx = x.abs().topk(KEEP, dim=-1).indices
        y.scatter_(-1, idx, x.gather(-1, idx))
    return y


def main():
    torch.set_num_threads(int(opt["--threads"]))
    torch.set_grad_enabled(False)
    os.makedirs(out_dir, exist_ok=True)
    ids = [int(v) for v in open(ids_path).read().split()]
    T = len(ids)
    sel = [int(v) for v in opt["--sel"].split(",") if v]
    r = GGUFReader(path, "r")
    ts = {t.name: t for t in r.tensors}
    F64 = opt["--f64"] == "1"
    rms = R.rms
    if F64:
        torch.set_default_dtype(torch.float64)

        def f32(t):
            return R.f32(t).double()

        def dq(t):
            return R.dequant_q4k(t).double()

        def rope(x, p):
            inv = 1.0 / (R.ROPE_BASE ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
            ang = p.double()[:, None] * inv[None, :]
            cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
            x1, x2 = x[..., 0::2], x[..., 1::2]
            return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    elif opt["--rope"] == "full64":
        f32, dq = R.f32, R.dequant_q4k

        def rope(x, p):
            inv = 1.0 / (R.ROPE_BASE ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
            ang = p.double()[:, None] * inv[None, :]
            cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
            x1, x2 = x[..., 0::2].double(), x[..., 1::2].double()
            return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2).float()
    elif opt["--rope64"] == "1":
        f32, dq = R.f32, R.dequant_q4k

        def rope(x, p):
            inv = 1.0 / (R.ROPE_BASE ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
            ang = p.double()[:, None] * inv[None, :]
            cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
            x1, x2 = x[..., 0::2], x[..., 1::2]
            return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    else:
        f32, dq, rope = R.f32, R.dequant_q4k, R.rope_interleaved
    t0 = time.time()
    te = ts["token_embd.weight"]
    raw = np.asarray(te.data).reshape(202048, -1)

    class Rows:
        def __init__(self, data, shape):
            self.data, self.shape = data, shape
    uniq = sorted(set(ids))
    emb = dq(Rows(np.ascontiguousarray(raw[uniq]), (D, len(uniq))))
    x = rms(emb[[uniq.index(i) for i in ids]], EPS)
    pos = torch.arange(T)
    scale = 1.0 / math.sqrt(HD)
    sel_xa = np.zeros((N_LAYER, len(sel), D), np.float32)
    sel_xf = np.zeros((N_LAYER, len(sel), D), np.float32)
    rep = N_HEAD // N_KV
    # the additive masks of reference B, built per block of query rows for long prompts (same values)
    for il in range(N_LAYER):
        p = f"blk.{il}."
        is_swa = (il % 4) != 3
        h = rms(x, EPS) * f32(ts[p + "attn_norm.weight"])
        stat("h_attn", il, h)
        q = (r16(h, "q", il) @ dq(ts[p + "attn_q.weight"]).T).view(T, N_HEAD, HD)
        k = (r16(h, "k", il) @ dq(ts[p + "attn_k.weight"]).T).view(T, N_KV, HD)
        v = (r16(h, "v", il) @ dq(ts[p + "attn_v.weight"]).T).view(T, N_KV, HD)
        q = rms(q, EPS) * f32(ts[p + "attn_q_norm.weight"])
        k = rms(k, EPS) * f32(ts[p + "attn_k_norm.weight"])
        if is_swa:
            q, k = rope(q, pos), rope(k, pos)
        stat("K", il, k), stat("V", il, v), stat("Q", il, q)
        if il in K16:
            k = q_i16(k) if opt["--kvq"] == "i16" else rnd(k, KBITS)
        if il in V16:
            v = q_i16(v) if opt["--kvq"] == "i16" else rnd(v, VBITS)
        a = torch.empty((T, N_HEAD, HD))
        BQ = 2048 if T > 4096 else T                      # query rows per block (memory); reference B: one block
        for kvh in range(N_KV):
            kk, vv = k[:, kvh], v[:, kvh]
            for b0 in range(0, T, BQ):
                b1 = min(T, b0 + BQ)
                qq = q[b0:b1, kvh * rep:(kvh + 1) * rep].permute(1, 0, 2)
                delta = pos[b0:b1, None] - pos[None, :b1]
                ok = (delta >= 0) & (delta < WINDOW) if is_swa else delta >= 0
                att = torch.matmul(qq, kk[:b1].T) * scale
                att = torch.softmax(att + torch.where(ok, 0.0, float("-inf")), dim=-1)
                a[b0:b1, kvh * rep:(kvh + 1) * rep] = torch.matmul(att, vv[:b1]).permute(1, 0, 2)
                del att
        a = a.reshape(T, N_HEAD * HD) * torch.sigmoid(r16(h, "gate", il) @ dq(ts[p + "attn_gate.weight"]).T)
        stat("o_in", il, a)
        a = r16(a, "o", il) @ dq(ts[p + "attn_output.weight"]).T
        x = x + rms(a, POST_EPS) * f32(ts[p + "post_attention_norm.weight"])
        if sel:
            sel_xa[il] = x[sel].numpy()
        h = rms(x, EPS) * f32(ts[p + "ffn_norm.weight"])
        stat("h_ffn", il, h)
        g = torch.nn.functional.silu(r16(h, "fgate", il) @ dq(ts[p + "ffn_gate.weight"]).T)
        g = g * (r16(h, "fup", il) @ dq(ts[p + "ffn_up.weight"]).T)
        stat("fdown_in", il, g)
        f = r16(g, "fdown", il) @ dq(ts[p + "ffn_down.weight"]).T
        del g
        x = x + rms(f, POST_EPS) * f32(ts[p + "post_ffw_norm.weight"])
        if sel:
            sel_xf[il] = x[sel].numpy()
        if opt["--layers-all"] == "1":
            x.float().numpy().tofile(os.path.join(out_dir, f"L{il}.xf.f32"))
        print(f"layer {il} t={time.time() - t0:.0f}s", flush=True)
    x.float().numpy().tofile(os.path.join(out_dir, "final.f32"))
    if STATS:
        json.dump(STATS, open(os.path.join(out_dir, "stats.json"), "w"))
    if sel:
        sel_xa.tofile(os.path.join(out_dir, "sel_xa.f32"))
        sel_xf.tofile(os.path.join(out_dir, "sel_xf.f32"))
    json.dump({"T": T, "sel": sel, "act16": opt["--act16"], "k16": opt["--k16"], "v16": opt["--v16"], "keep": KEEP, "bits": BITS, "f64": opt["--f64"] == "1", "rope64": opt["--rope64"] == "1", "rope": opt["--rope"], "kvq": opt["--kvq"], "kbits": KBITS, "vbits": VBITS, "head16": 0 in ACT["head"], "ids": ids_path,
               "seconds": time.time() - t0}, open(os.path.join(out_dir, "meta.json"), "w"))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
