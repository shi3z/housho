# Precision study hand-off (from branch muse-spa to muse-prec), 2026-12-25

Status: cause of the long-prompt limit failure NOT established at the level of operations/layers. Established by
measurement (one switch at a time, `results/muse-spa/92051..92053_spa_recon_*.sh.log`, table by `recon_table.py`):
scalar linears + float32 K/V: 0.0143 (ref attention) / 0.0126 (tc attention); Tensor-Core linears alone: 0.939;
float16 K/V alone: 0.836; default (both, fast): 0.488; default with tc attention: 0.700. ref = fast = ring off = ring
on, bit for bit. Every repeated configuration was bit-reproducible. The tracing below has NOT been run on the GPU
dumps yet (only a one-layer self-test of the script).

## GPU dumps (exist now; scratchpad, not durable: a reboot or cleanup removes them)

    /tmp/claude-1000/s/361883821474/scratchpad/spa/dump/fast   default: Tensor-Core linears, fast attention, float16 K/V, ring
    /tmp/claude-1000/s/361883821474/scratchpad/spa/dump/tc     the same with HOUSHO_MUSE_ATTN=tc
    (9.3 GB each; made by scripts/gpu_slot/spa/92054_spa_dump.sh with tests/muse_diag_dump --dump, binary
    .../scratchpad/spa/bin/muse_diag_dump.v10, long prompt of 2,675 tokens, 1,024-row chunks; log
    results/muse-spa/92054_spa_dump.sh.log)

Exact pass (reference B, float32, CPU; made by scripts/muse_diag_factors.py --dump on muse-diag):

    /home/shi3z/git/housho-ext/muse-study/ref/diag/long        the same file names

Format: raw little-endian float32, one file per layer k = 0..51 and point, rows = positions 0..2674:

| file | row width | content | operations lumped in it |
|---|---:|---|---|
| `L<k>.k.f32` | 256 (2 K/V heads x 128) | K row as stored, float32 BEFORE the float16 cast | input RMSNorm, K projection, K norm, RoPE (sliding layers only) |
| `L<k>.v.f32` | 256 | V row before the cast | input RMSNorm, V projection |
| `L<k>.att.f32` | 4,096 (32 heads x 128) | gated attention output, before the output projection | Q projection, Q norm, RoPE, scores, softmax, PV sum, sigmoid gate |
| `L<k>.xa.f32` | 6,656 | residual after the attention branch | output projection, post-attention RMSNorm, addition |
| `L<k>.xf.f32` | 6,656 | residual after the feed-forward branch | RMSNorm, gate / up projections, SiLU, down projection, post norm, addition |

Also in a GPU dump directory: `top_ids.i32`, `top_vals.f32` ([T][20] top-20 of every position), `hash.u64`,
`special_logits.f32` (all logits at --special 872,964,1856,1882,2078,2420,2441,1021,1883,2674), `f16.txt`.
Q, the scores and the softmax are not dumped; a finer split needs new dump points in src/native/cuda/muse_layer.cu
(MuseDiag) or the CPU evaluation of the exact layer on the GPU's inputs, which muse_trace.py does.

## Scripts (CPU only; python of the study: /home/shi3z/git/housho-ext/muse-study/venv-hf/bin/python3 -I)

    M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
    X=/home/shi3z/git/housho-ext/muse-study
    D=/tmp/claude-1000/s/361883821474/scratchpad/spa/dump

    # chained and local (teacher-forced) error per layer and point, contribution of operations and of 4-layer groups
    CUDA_VISIBLE_DEVICES= $X/venv-hf/bin/python3 -I scripts/gpu_slot/spa/muse_trace.py $M $X/ref/long2675.hf_ids.txt \
        $X/ref/diag/long $D/fast <out_dir> $X/tools --threads 16 [--states full|min] [--layers N] [--positions 872,964,...]
    # -> <out_dir>/trace.json (trace.partial.json after every layer), one progress line per layer.
    # Cost: about 26 s for one layer with 6 states on 16 threads (self-test); --states full has 26 states
    # (estimate 50-60 min for 52 layers; NOT measured).

    # sampling-distribution metrics (temperature 1, top_k 64, top_p 0.95) of runs against the exact pass
    CUDA_VISIBLE_DEVICES= $X/venv-hf/bin/python3 -I scripts/gpu_slot/spa/muse_dist.py $M $X/ref/diag/long $X/tools \
        <out.json> fast=$D/fast tc=$D/tc --threads 20          # about 2 minutes; result: results/muse-spa/dist_fast_tc.{log,json}

    # logits of muse_cuda_check runs (--out directories) against reference B: max, mean, flips, 5 worst positions
    python3 scripts/gpu_slot/spa/recon_table.py $X/ref NAME=<out_dir> [...] [--prompt long2675|chat957|short]

What muse_trace.py does and does not do: the local error feeds the GPU's own input of an operation into the exact
float32 layer (not the reference state into the GPU layer: no engine change, no GPU time); the contribution states
add the measured local errors to an exact propagation (classes K, V, S = float16 cast of K/V, A = Q/gate projections
+ attention kernel, O = output branch, F = feed-forward branch; `only_X`, `but_X` = X replaced by the reference,
`grp_a_b` = layers a..b only). Logits of the states are compared at the exact pass's top-20 ids (not the tool's
shared-top-20 metric). Layer 0 uses the exact embedding as the GPU's input. Known weakness of muse_dist.py: the
head's arithmetic on the GPU is not included (check line: max 0.002 against the GPU's own top-20 logits); `sample`
orders candidates by probability, so two nearly equal candidates that swap give other tokens (`sample_id` does not).

## Other pieces

* Diagnosis switches added on muse-spa (diagnosis only): HOUSHO_MUSE_ATTN_TC_DIAG (bits 1 float32 K/V rows, 2
  three-term split, 4 scaled weights, 8 float32 scores); HOUSHO_MUSE_KV_F32=1 with HOUSHO_MUSE_ATTN=tc runs the tc
  kernel on float32 rows (src/native/cuda/muse_layer.cu). Results: results/muse-spa/9201 (one layer against float64),
  9204, 9205. No variant passes the limits; the owner stopped that line.
* Slot scripts must create their output directory and be dry-run with DRY=1 before queueing (9202 / 9203 were lost).
* Problem positions: 872 (argmax flip with tc attention at reference margin 0.218), 964, 1856, 1882, 2078, 2420, 2441.
