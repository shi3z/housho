#!/usr/bin/env python3
"""Muse Glimmer precision study, task 2: which stage of the Tensor-Core Q4_K product loses precision (CPU only).

  CUDA_VISIBLE_DEVICES= python3 -I lin_stages.py <model.gguf> <probe_dir> <out.json> --positions scripts/prec/positions_long2675.txt
        [--threads 12] [--layers 0-51]

<probe_dir>: files of tests/muse_diag_dump --lin (one GPU pass): per layer the real input rows of the 8 products at the
probe positions (L<k>.in_{h1,att,h2,ff}.f32) and, for the SAME input rows, the output of the Tensor-Core kernel
(L<k>.<name>.tc.f32) and of the scalar kernel (L<k>.<name>.sc.f32).

Per product, every value in float64 unless said otherwise (x = float32 input, xh = x rounded to float16, d / b = the
block's float32 scale and offset, q = 4-bit code):
  Y0   sum of fl32(fl32(d q) - b) x          the yardstick: the weights as the format defines them, exact sum
  Y1   sum of (d (q - 8) - e) x              e = fl32(b - 8 d): the weight form of the Tensor-Core kernel    -> Y1 - Y0: weight expansion and scale / offset form
  Y2   sum of (d (q - 8) - e) xh                                                                              -> Y2 - Y1: float16 rounding of the activations
  Y3   the kernel's float32 arithmetic emulated: p_b = 16 chained 16-term sums (each exact, then rounded to
       float32), s_b = float32 sum of xh in the kernel's order, u_b = fl32(d p_b - fl32(e s_b)), y = float32 sum
       of u_b over the blocks                                                                                 -> Y3 - Y2: accumulator and scale / offset arithmetic
  Y4   the Tensor-Core kernel's output on the GPU                                                             -> Y4 - Y3: the real multiply-accumulate against the ideal one
  Ysc  the scalar kernel's output on the GPU                                                                  -> Ysc - Y0: float32 arithmetic of the scalar kernel
(There is no output conversion: both kernels write float32. The addition to the residual is examined separately.)
Statistics of a difference: RMS, p99, p99.9 and max of |difference| / RMS(Y0 of the row), over the probe rows; for
the problem and the control positions separately. Input statistics: max |x|, max / RMS, share of the float16
rounding error's output energy caused by the 8 largest-magnitude input elements.
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from gguf import GGUFReader

args = sys.argv[1:]
path, probe, out_path = args[:3]
opt = {"--threads": "12", "--layers": "0-51", "--positions": ""}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
torch.set_num_threads(int(opt["--threads"]))
torch.set_grad_enabled(False)
groups = {ln.split()[0]: [int(v) for v in ln.split()[1].split(",")] for ln in open(opt["--positions"]) if ln.strip()}
order = sorted(sum(groups.values(), []))            # the tool writes the rows in ascending position
gidx = {g: [order.index(p) for p in ps] for g, ps in groups.items()}
la, _, lb = opt["--layers"].partition("-")
LAYERS = range(int(la), int(lb or la) + 1)
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
PRODUCTS = [("q", "attn_q", "h1"), ("k", "attn_k", "h1"), ("v", "attn_v", "h1"), ("gate", "attn_gate", "h1"), ("o", "attn_output", "att"), ("ffn_gate", "ffn_gate", "h2"),
            ("ffn_up", "ffn_up", "h2"), ("ffn_down", "ffn_down", "ff")]
# column order of the 16 mma of a super-block (q4k_tc.cu): c = 0..3, h = 0..1: 64c + 16h, then 64c + 32 + 16h
MMA_COLS = [64 * c + 32 * hi + 16 * h for c in range(4) for h in range(2) for hi in range(2)]


def blocks(t):
    """codes [rows][nb][256] int8, d [rows][nb] float64 (float32 values), b = fl32(dmin * m) [rows][nb]"""
    n_in, n_out = int(t.shape[0]), int(t.shape[1])
    raw = np.ascontiguousarray(np.asarray(t.data)).reshape(-1, 144)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(-1)
    s = raw[:, 4:16].astype(np.int32)
    sc = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1)
    mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    if not ((sc == 1).all() and (mn == mn[:, :1]).all()):
        raise SystemExit("non-uniform block")
    qs = raw[:, 16:144].reshape(-1, 4, 32)
    q = np.stack([qs & 15, qs >> 4], 2).reshape(-1, 256).astype(np.int8)
    b = (dmin * mn[:, 0].astype(np.float32)).astype(np.float32)
    nb = n_in // 256
    return torch.from_numpy(q).reshape(n_out, nb, 256), torch.from_numpy(d.astype(np.float64)).reshape(n_out, nb), torch.from_numpy(b.astype(np.float64)).reshape(n_out, nb)


def f32r(x):
    return x.float().double()


def stage_values(q, d, b, x):
    """x [n][cols] float32 -> Y0..Y3, each [n][rows] float64"""
    rows, nb, _ = q.shape
    n = x.shape[0]
    xd = x.double()
    xh = x.half().double()
    qf = q.double()
    w0 = f32r(f32r(d[..., None] * qf) - b[..., None]).reshape(rows, nb * 256)
    y0 = xd @ w0.T
    del w0
    e = f32r(b - 8.0 * d)
    w1 = (d[..., None] * (qf - 8.0) - e[..., None]).reshape(rows, nb * 256)
    y1 = xd @ w1.T
    y2 = xh @ w1.T
    del w1
    # Y3: the kernel's float32 arithmetic
    c8 = (qf - 8.0).permute(1, 0, 2).contiguous()                 # [nb][rows][256]
    xb = xh.reshape(n, nb, 256).permute(1, 2, 0).contiguous()     # [nb][256][n]
    p = torch.zeros((nb, rows, n), dtype=torch.float64)
    for c0 in MMA_COLS:
        p = f32r(p + torch.bmm(c8[:, :, c0:c0 + 16], xb[:, c0:c0 + 16, :]))
    # s_b: lane j adds its 8 elements in order (float32), then the xor-shuffle tree over the 32 lanes
    xs = x.half().float().reshape(n, nb, 32, 8)
    s = torch.zeros((n, nb, 32), dtype=torch.float32)
    for i in range(8):
        s = s + xs[..., i]
    for o in (16, 8, 4, 2, 1):
        s = s + s[..., [j ^ o for j in range(32)]]
    s0 = s[..., 0].double().permute(1, 0)                          # [nb][n]
    u = f32r(d.T[:, :, None] * p - f32r(e.T[:, :, None] * s0[:, None, :]))        # [nb][rows][n]
    y3 = torch.zeros((rows, n), dtype=torch.float64)
    for bi in range(nb):
        y3 = f32r(y3 + u[bi])
    return y0, y1, y2, y3.T.contiguous(), xd, xh


def dstat(delta, scale, idx):
    v = (delta[idx].abs() / scale[idx, None]).reshape(-1)
    return [float(v.pow(2).mean().sqrt()), float(torch.quantile(v, 0.99)) if v.numel() < 16_000_000 else float(np.quantile(v.numpy(), 0.99)),
            float(np.quantile(v.numpy(), 0.999)), float(v.max())]


out = {"groups": groups, "stat": ["rms", "p99", "p99.9", "max"], "layers": []}
for il in LAYERS:
    rec = {"layer": il, "products": {}}
    for name, tname, inp in PRODUCTS:
        t = ts[f"blk.{il}.{tname}.weight"]
        cols, rows = int(t.shape[0]), int(t.shape[1])
        x = torch.from_numpy(np.fromfile(os.path.join(probe, f"L{il}.in_{inp}.f32"), np.float32).reshape(-1, cols))
        y4 = torch.from_numpy(np.fromfile(os.path.join(probe, f"L{il}.{name}.tc.f32"), np.float32).reshape(-1, rows)).double()
        ysc = torch.from_numpy(np.fromfile(os.path.join(probe, f"L{il}.{name}.sc.f32"), np.float32).reshape(-1, rows)).double()
        q, d, b = blocks(t)
        y0, y1, y2, y3, xd, xh = stage_values(q, d, b, x)
        scale = y0.pow(2).mean(-1).sqrt()
        o = {"rows": rows, "cols": cols, "bit_equal_y3_y4": float((y3.float() == y4.float()).double().mean())}
        for g in ("problem", "control"):
            ix = gidx[g]
            o[g] = {"weight_form": dstat(y1 - y0, scale, ix), "act_f16": dstat(y2 - y1, scale, ix), "f32_arith": dstat(y3 - y2, scale, ix), "mma_real": dstat(y4 - y3, scale, ix),
                    "tc_total": dstat(y4 - y0, scale, ix), "scalar_total": dstat(ysc - y0, scale, ix), "tc_minus_scalar": dstat(y4 - ysc, scale, ix)}
        # input statistics and attribution of the rounding error to the largest elements
        ax = xd.abs()
        qf = q.double()
        e = f32r(b - 8.0 * d)
        col2 = ((d[..., None] * (qf - 8.0) - e[..., None]).pow(2).sum(0)).reshape(-1)          # squared column norms of W
        dx2 = (xh - xd).pow(2)
        en = dx2 * col2[None, :]
        top8 = ax.topk(8, dim=-1).indices
        o["input"] = {"max_abs": float(ax.max()), "max_over_rms": [float(v) for v in torch.quantile(ax.amax(-1) / xd.pow(2).mean(-1).sqrt(), torch.tensor([0.5, 1.0], dtype=torch.float64))],
                      "top8_share_of_rounding_energy": [float(v) for v in torch.quantile(en.gather(1, top8).sum(-1) / en.sum(-1), torch.tensor([0.5, 1.0], dtype=torch.float64))],
                      "top8_share_of_input_energy": float((xd.pow(2).gather(1, top8).sum(-1) / xd.pow(2).sum(-1)).median()),
                      "top1_channel_mode": int(torch.mode(ax.argmax(-1)).values), "below_f16_normal": float((ax < 6.103515625e-05).double().mean())}
        rec["products"][name] = o
        c = o["control"]
        print(f"L{il:2d} {name:8s} ctl rel-rms: weight {c['weight_form'][0]:.1e} act16 {c['act_f16'][0]:.1e} f32arith {c['f32_arith'][0]:.1e} mma {c['mma_real'][0]:.1e} | tc total {c['tc_total'][0]:.1e} "
              f"(max {c['tc_total'][3]:.1e}) scalar {c['scalar_total'][0]:.1e} | problem tc {o['problem']['tc_total'][0]:.1e} | y3==y4 {100 * o['bit_equal_y3_y4']:.1f}% | in max {o['input']['max_abs']:.3g} "
              f"max/rms {o['input']['max_over_rms'][0]:.1f} top8 share {o['input']['top8_share_of_rounding_energy'][0]:.2f}", flush=True)
        del q, d, b, y0, y1, y2, y3, y4, ysc
    out["layers"].append(rec)
    json.dump(out, open(out_path, "w"))
print("done")
