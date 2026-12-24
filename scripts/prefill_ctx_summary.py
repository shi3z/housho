#!/usr/bin/env python3
"""Summary of scripts/prefill_ctx_profile.sh: prompt evaluation at context L, last step(s) of 1,024 tokens only.

    prefill_ctx_summary.py <out dir> [--window-steps 1]

Per L and configuration: ms per step and tok/s of the window (plain run), kernel time by group (run under Nsight Systems),
bytes the attention and indexer kernels read per step (from the formulas below, and counted by the engine when the
pre_stats run exists), and bytes / kernel time against the streaming rate of the card measured in the same pass (membw).

Formulas (src/native/cuda/layer.cu; constants of the checkpoint: 12 attention layers, 24 query heads on 2 key/value heads of
256 dimensions, K and V rows float16 = 1,024 bytes each, indexer 4 heads x 128 dimensions, keys float16 = 256 bytes per
position, position blocks of r = 4, top 512 blocks = 2,048 positions, budget 2,051). For a row whose context is n = pos + 1:
    attended(n)       = n                      if n <= 2,051      (k_vis_all)
                      = 2,048 + n mod 4        otherwise          (k_idx_select: 512 blocks + the incomplete tail block)
    K bytes           = attended * 1,024       (k_attn_scores_rt; 6,144 multiply-adds per attended position)
    V bytes           = attended * 1,024       (k_attn_out_part_rt; 6,144 multiply-adds per attended position)
    score buffer      = attended * 24 * 4      written by the scores, read and written twice by the softmax, read by the sum
    indexer scores    = floor(n / 4) blocks * 512 bytes of pooled keys (float32), 512 multiply-adds per block  (k_idx_score_run)
    indexer keys      = floor(n_last / 4) * 4 * 256 bytes once per run of a sequence in the step               (k_idx_pool)
K and V bytes do not grow with L beyond 2,051 positions; the indexer's do. These are bytes requested by the kernels: rows
attended by several rows of a step, and the pooled keys, are served from the caches when they fit (the engine's count gives
the unique K rows per layer and step)."""
import datetime, glob, os, re, sys

out = sys.argv[1]
N_ATTN, N_HEAD, N_KV, HD, IDX_H, IDX_D, R, TOPK, CHUNK = 12, 24, 2, 256, 4, 128, 4, 2048, 1024
KV_ROW = N_KV * HD * 2
GROUPS = [  # first match wins
    ("indexer", ("k_idx_", "k_run_of", "k_vis_all")),
    ("attention score", ("k_attn_scores", "k_attn_softmax", "k_attn_prep")),
    ("attention weighted sum", ("k_attn_out",)),
    ("dense", ("q8_dense", "q6_dense", "k_dot", "k_mix_", "k_silu_mul")),
    ("MoE", ("moe_", "to_half", "k_ffn_out")),
    ("recurrent", ("k_gdn_", "k_l2", "k_trivial_runs")),
]


def attended(n):
    return n if n <= TOPK + R - 1 else TOPK + n % R


def formula(rows):
    """rows: list of (context n of the row, True if it is the last row of its run). Bytes and multiply-adds per step, all 12 layers."""
    att = sum(attended(n) for n, _ in rows)
    blocks = sum(n // R for n, _ in rows if n > TOPK + R - 1)
    pooled = sum(n // R for n, last in rows if last and n > TOPK + R - 1)
    return dict(K=N_ATTN * att * KV_ROW, V=N_ATTN * att * KV_ROW, score_buf=N_ATTN * att * N_HEAD * 4, idx_pooled_read=N_ATTN * blocks * IDX_D * 4,
                idx_keys=N_ATTN * pooled * R * IDX_D * 2, mac_scores=N_ATTN * att * N_KV * HD * (N_HEAD // N_KV), mac_idx=N_ATTN * blocks * IDX_H * IDX_D)


def read(path):
    try:
        return open(path, errors="replace").read()
    except OSError:
        return ""


def fields(line):
    f = line.split()
    return {f[i]: f[i + 1] for i in range(0, len(f) - 1)}


def grep(text, start):
    for l in text.splitlines():
        if l.startswith(start):
            return l
    return ""


def breakdown(path):
    """kernel ms per step by name, total kernel ms per step, window ms per step"""
    t = read(path)
    kern, total, window, on = {}, None, None, False
    for l in t.splitlines():
        m = re.search(r"window_ms_per_step ([\d.]+)", l)
        if m: window = float(m.group(1))
        m = re.search(r"kernel_ms ([\d.]+)", l)
        if m: total = float(m.group(1))
        if l.startswith("kernels (per step)"):
            on = True
            continue
        if on and l.startswith("  "):
            p = l.rsplit(None, 3)
            if len(p) == 4:
                try: kern[p[0].strip()] = float(p[2])
                except ValueError: pass
    return kern, total, window


def group_ms(kern, total):
    g = {name: 0.0 for name, _ in GROUPS}
    for k, ms in kern.items():
        base = re.sub(r"<.*$", "", k.split("::")[-1])
        for name, prefixes in GROUPS:
            if base.startswith(prefixes):
                g[name] += ms
                break
    g["other"] = (total if total is not None else sum(kern.values())) - sum(g.values())   # includes kernels below the 40 longest
    return g


def ms_of(kern, prefix):
    return sum(ms for k, ms in kern.items() if re.sub(r"<.*$", "", k.split("::")[-1]).startswith(prefix))


def gpu_state(csv_path, t0=None, t1=None):
    """temperature max, clock min, power mean over the samples of the window (of the whole run when the window has none)"""
    rows = []
    for l in read(csv_path).splitlines()[1:]:
        p = [x.strip() for x in l.split(",")]
        try:
            ts = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((ts, float(p[1]), float(p[2].split()[0]), float(p[3].split()[0])))
        except (ValueError, IndexError):
            continue
    if not rows: return "no gpu.csv samples"
    sel = [r for r in rows if t0 is not None and t0 - 1.0 <= r[0] <= t1 + 1.0]
    where = "window" if sel else "run"
    sel = sel or rows
    return f"{where}: {max(r[1] for r in sel):.0f} C, {min(r[2] for r in sel):.0f} MHz, {sum(r[3] for r in sel) / len(sel):.0f} W ({len(sel)} samples); run max {max(r[1] for r in rows):.0f} C, min {min(r[2] for r in rows):.0f} MHz"


def membw(path):
    """best streaming read / write / copy rate over the largest sizes (GB/s, 1e9 bytes)"""
    best = {}
    for l in read(path).splitlines():
        m = re.match(r"MEMBW size_mib (\d+) element (\S+) blocks (\d+) read_gib_s ([\d.]+) write_gib_s ([\d.]+) copy_gib_s ([\d.]+)", l)
        if m and int(m.group(1)) >= 512:
            for k, v in zip(("read", "write", "copy"), m.groups()[3:]):
                best[k] = max(best.get(k, 0), float(v) * 1.073741824)
    return best


def gb(x): return f"{x / 1e9:.3f}"


ctxs = sorted({int(m.group(1)) for p in glob.glob(os.path.join(out, "c*_*.txt")) for m in [re.match(r"c(\d+)_", os.path.basename(p))] if m})
if not ctxs: sys.exit(f"no runs in {out}")
print(f"# {out}\n# bytes: 1 GB = 1e9 bytes, per step of {CHUNK} tokens over the {N_ATTN} attention layers; rates in GB/s; multiply-adds in 1e12/s")
for L in ctxs:
    bw = membw(os.path.join(out, f"c{L}_membw.txt"))
    print(f"\n== context {L}")
    print("streaming rate of the card after the profiled run (native_cuda_kernel_bench membw, sizes >= 512 MiB, best): " +
          (f"read {bw['read']:.0f} write {bw['write']:.0f} copy {bw['copy']:.0f} GB/s; {gpu_state(os.path.join(out, f'c{L}_membw.gpu.csv'))}" if bw else "not measured"))
    stats = fields(grep(read(os.path.join(out, f"c{L}_pre_stats.txt")), "ATTN prefill_window"))
    for cfg in ("default", "all"):
        base = os.path.join(out, f"c{L}_pre_{cfg}")
        txt = read(base + ".txt")
        res = fields(grep(txt, "RESULT prefill_window"))
        if not res:
            print(f"-- prefill, {cfg}: no result ({grep(txt, 'RESULT') or 'exit ' + read(base + '.exit').strip()})")
            continue
        steps, first, tokens = int(res["steps"]), int(res["first_position"]), int(res["tokens"])
        w = fields(grep(txt, "WINDOW"))
        st = gpu_state(base + ".gpu.csv", float(w["unix_start"]), float(w["unix_end"])) if w else gpu_state(base + ".gpu.csv")
        print(f"-- prefill, {cfg}: {float(res['ms_per_step']):.1f} ms per step, {float(res['ms_per_token']):.4f} ms per token, {float(res['tok_s']):.1f} tok/s "
              f"(positions {first}..{first + tokens - 1}, {steps} step(s)); {st}")
        f = formula([(p + 1, p == first + tokens - 1) for p in range(first, first + tokens)])
        f = {k: v / steps for k, v in f.items()}
        print(f"   formula, per step: K {gb(f['K'])} GB, V {gb(f['V'])} GB, score buffer {gb(f['score_buf'])} GB (written once, read 3x, rewritten 2x), "
              f"pooled indexer keys read {gb(f['idx_pooled_read'])} GB, indexer keys pooled {gb(f['idx_keys'])} GB")
        if stats:
            print(f"   counted (pre_stats run): K {gb(float(stats['K_bytes_per_step']))} GB, V {gb(float(stats['V_bytes_per_step']))} GB, unique K rows {gb(float(stats['K_unique_bytes_per_step']))} GB "
                  f"({float(stats['distinct_rows_per_layer_step']):.0f} rows and {float(stats['distinct_pages_per_layer_step']):.0f} pages per layer and step), "
                  f"positions shared with the previous row {100 * float(stats['overlap_with_previous_row']):.1f} %, pooled keys read {gb(float(stats['idx_pooled_read_bytes_per_step']))} GB, "
                  f"indexer keys {gb(float(stats['idx_key_bytes_per_step']))} GB; indexer path: per run {stats['calls_pooled_per_run']}, per token {stats['calls_per_token']}, none {stats['calls_dense']}")
        nb = base + "_nsys"
        kern, total, window = breakdown(nb + ".breakdown.txt")
        nres = fields(grep(read(nb + ".txt"), "RESULT prefill_window"))
        if not kern or total is None:
            print(f"   under Nsight Systems: no breakdown (exit {read(nb + '.exit').strip()})")
            continue
        g = group_ms(kern, total)
        print(f"   under Nsight Systems: {float(nres.get('ms_per_step', 0)):.1f} ms per step wall, kernel time {total:.1f} ms per step; by group (ms, share): " +
              ", ".join(f"{k} {v:.1f} ({100 * v / total:.1f} %)" for k, v in g.items()))
        for label, prefix, nbytes, mac in (("attention scores (K rows)", "k_attn_scores", f["K"], f["mac_scores"]), ("weighted sum (V rows)", "k_attn_out_part", f["V"], f["mac_scores"]),
                                           ("softmax (score buffer, 2 reads + 2 writes)", "k_attn_softmax", 4 * f["score_buf"], 0),
                                           ("indexer scores (pooled keys)", "k_idx_score", f["idx_pooled_read"], f["mac_idx"]), ("indexer pooling (keys)", "k_idx_pool", f["idx_keys"], 0)):
            ms = ms_of(kern, prefix)
            if ms <= 0: continue
            rate = nbytes / 1e9 / (ms / 1e3)
            print(f"   {label}: {ms:.2f} ms per step, {gb(nbytes)} GB requested -> {rate:.0f} GB/s" + (f" = {100 * rate / bw['read']:.0f} % of the streaming read rate" if bw else "") +
                  (f", {mac / (ms / 1e3) / 1e12:.2f}e12 multiply-adds/s" if mac else ""))
    for name in sorted(glob.glob(os.path.join(out, f"c{L}_dec*_all.txt"))):
        base = name[:-4]
        txt = read(name)
        res = fields(grep(txt, "RESULT batch"))
        if "ms_per_step" not in res:
            print(f"-- decode: no result ({grep(txt, 'RESULT') or 'exit ' + read(base + '.exit').strip()})")
            continue
        B, S = int(res["batch"]), int(res["steps"])
        nb_max = (L + S + 80) // R
        runs_fit = min(max(B, CHUNK), (256 << 20) // (nb_max * IDX_D * 4))
        f = formula([(L + 5 + S // 2, True)] * B)   # every row is a run of its own; context in the middle of the measured steps
        print(f"-- decode, all switches, {B} sequences: {float(res['ms_per_step']):.2f} ms per step, {float(res['tok_s']):.1f} tok/s, {float(res['ms_per_step']) / B:.3f} ms per token; {gpu_state(base + '.gpu.csv')}")
        print(f"   formula, per step: K {gb(f['K'])} GB, V {gb(f['V'])} GB, indexer keys pooled {gb(f['idx_keys'])} GB, pooled keys read {gb(f['idx_pooled_read'])} GB; "
              f"pooled-key workspace holds {runs_fit} runs" + (" -> FEWER THAN THE BATCH: the engine uses the per-token indexer kernel (k_idx_score) in these steps" if runs_fit < B else ""))
        kern, total, _ = breakdown(base + "_nsys.breakdown.txt")
        if kern and total is not None:
            g = group_ms(kern, total)
            print(f"   under Nsight Systems: kernel time {total:.2f} ms per step; by group (ms, share): " + ", ".join(f"{k} {v:.2f} ({100 * v / total:.1f} %)" for k, v in g.items()))
            for label, prefix, nbytes in (("attention scores (K rows)", "k_attn_scores", f["K"]), ("weighted sum (V rows)", "k_attn_out_part", f["V"]), ("indexer pooling (keys)", "k_idx_pool", f["idx_keys"]),
                                          ("indexer scores", "k_idx_score", f["idx_pooled_read"])):
                ms = ms_of(kern, prefix)
                if ms > 0: print(f"   {label}: {ms:.3f} ms per step, {gb(nbytes)} GB requested -> {nbytes / 1e9 / (ms / 1e3):.0f} GB/s")
