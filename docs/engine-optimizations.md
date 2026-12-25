# HOUSHO native CUDA engine: optimisation results and engineering ideas

Written 2026-12-25. This document collects, in one place, what the native CUDA inference engine of HOUSHO does to
be fast, what each idea bought when it was measured, how each one was checked for correctness, and what failed.
It is a digest: every number is copied from a file named beside it, and the files stay the authority.

## 1. Scope and reading guide

### 1.1 Marks used for every number

| mark | meaning |
|---|---|
| **MEASURED** | a run on the GPU of this machine; "one run" unless a count is given |
| **SIMULATED** | output of a CPU model fed with recorded traces; a prediction, never a result |
| **ARITHMETIC** | computed from measured sizes or rates by a stated formula |
| **HYPOTHESIS** | an explanation or plan that no run has confirmed |

Three kinds of throughput are never mixed: **pure decode** (synthetic; every sequence generates in every step),
**synthetic agent load** (engine-level or replayed turns, no tools), **real agent load** (benchmark tasks through
the harness, with tools and compaction; generated tokens over the wall time of the job). Prompt (prefill) tokens are
never added to generated tok/s. Real-agent runs on benchmark tasks are **development measurements, not official
scores**. Targets are stated as targets; section 2.3 lists those that are not met. A fourth family stands apart
from all three: the **cooperative multi-agent workload** of section 3.14 (N workers on one repository; purpose-built,
not Terminal-Bench). Its numbers are never placed in one table or figure with real-agent numbers.

### 1.2 Hardware

One NVIDIA A100 80GB PCIe, passively cooled, in a desktop board (24 cores, 125.6 GiB RAM). Under sustained load the
driver's software thermal slowdown starts at 83-84 C, below the 85 C maximum operating temperature; the SM clock
falls from 1,410 MHz to 555-1,250 MHz (MEASURED, `docs/engine-speed-plan.md` section 8 on `vcm3-speed`;
`docs/muse-glimmer-status.md` header on `muse-int`). No limit or safety setting was changed. Every table therefore
says **COLD** (cell started at <= 68-70 C, full clock) or **STEADY-STATE HOT** (83-85 C, throttled).

### 1.3 Two backends behind one interface

![Figure 1](figures/engine-opt/fig1_architecture.png)

*Figure 1: the scheduler and everything above it talk to an engine adapter; the adapter talks to a `GpuModel`,
chosen by `general.architecture` of the GGUF file (schematic).*

| | old backend: Qwen hybrid (`QwenGpu`, architecture `qwen4exp`) | current backend: Muse Glimmer 1.5 30B (`MuseGpu`, architecture `muse-glimmer`) |
|---|---|---|
| model | 48 layers, 512 experts (MoE), 36 recurrent delta-net layers, 12 block-sparse attention layers; GGUF UD-IQ4_XS | 52 dense layers, 32 query heads over 2 K/V heads, SwiGLU, official INT4 weights stored as Q4_K |
| per-sequence state | recurrent state 58.6 MiB + positional pages (about 27 KiB per position) | K/V pages only: 53,248 B per position inside the window, 13,312 B beyond it |
| allocated by the engine | 62.2-62.4 GiB in total (run logs) | 16.5 GiB in total with a 700-page pool, of it 13.2 GiB weights (tile layout) |
| status | frozen at tag `qwen-freeze-20261224` | main development |

Sources: `README.md`, `docs/virtual-context-memory.md` (`main`); `include/housho/native/cuda/gpu_model.h`,
`results/muse-tc/79c2_tc_final2.sh.log`, `results/muse-int/slot_logs/3q1_*.log` (`muse-int`);
`results/native_cuda/kv_poison/long_plain.txt` (`vcm3-speed`); `muse-study/official-model.md`.

### 1.4 Where things are

Since 2026-12-25 `main` contains `muse-int` (merged at `5ad0dc8`, with `net-pool`) and Muse Glimmer 1.5 30B is the
default model ([default-model-switch.md](default-model-switch.md)). The table and the branch names beside every
source below describe where each file was when this document was written; on `main` the same paths now exist.

| branch (worktree) | holds |
|---|---|
| `main` | old backend, agent runtime, load comparison of the old model (`results/official_benchmarks/dev_load_switches/`), this document |
| `muse-int` | Muse backend: merge of `muse` + `muse-tc` (Tensor-Core linears) + `muse-attn` (fast attention) + `muse-diag` + `sched-dev` + `muse-kv` (ring K/V) + `muse-sched` (scheduler policies). Status: `docs/muse-glimmer-status.md` |
| `speed` | old-model kernel switches; `docs/speed-config-20261223.md` |
| `vcm2` | old-model virtual context memory, state seats (VCM3), scheduler simulation |
| `vcm3-speed` | VCM3 + kernel switches integration check, fixed-cost profiles (`results/native_cuda/fixed_cost/`) |
| `sched-dev` | seat-count study (`docs/seat-count-and-work-conserving.md`) |
| `seqfix` | sequence-id exhaustion fix and its (invalid) GPU runs |
| `net-pool` | Docker network pool for many concurrent trials (`docs/docker-network-scaling.md`), not merged |

Study notes outside the repository (read-only, CPU): `muse-study/official-model.md`, `transformers-reference.md`,
`engine-reuse-map.md`, `speed-design.md`. Paths below are relative to the repository root of the branch named.

### 1.5 Defaults and switches

Muse (`docs/muse-glimmer-status.md` section 2, `docs/muse-scheduler.md` section 6; `muse-int`):

| switch | effect | default | verification status |
|---|---|---|---|
| `HOUSHO_MUSE_GEMM` | linear-layer kernel family: `tc` (Tensor Cores) or `scalar` (first implementation) | `tc` | passed the validation of section 4; `tc` agrees with `scalar` within a tolerance, not bit for bit |
| `HOUSHO_MUSE_TC_LAYOUT` | weight layout on the device: `tile`, `stored`, `both` | `tile` | logits identical to the stored layout (MEASURED) |
| `HOUSHO_MUSE_TC_SEGMENTS=1` | split-K summation (another order, other bits) | off | experimental, benchmark only |
| `HOUSHO_MUSE_ATTN` | `fast`, `ref` (reference kernel), `flash` (online softmax) | `fast` | `fast` byte-identical to `ref`; `flash` not validated |
| `HOUSHO_MUSE_ATTN_WS_MB` | score workspace of the fast kernel; `auto` sizes it from the configuration | 272 | equality of workspace and streaming kernels at large sizes not checked (queued) |
| `HOUSHO_MUSE_KV_RING` | 1: window layers keep the window only; 0: one pool | 1 since 2026-12-25 | identity checks passed; validation on the ring default byte-identical to ring off |
| `HOUSHO_MUSE_KV_F32=1` | float32 K/V | off | diagnosis only |
| `HOUSHO_MUSE_KV_CHECK`, `HOUSHO_KV_POISON` | page-table check and read counters before every step; freed pages filled with NaN | off | test modes |
| `HOUSHO_KV_HOST_GIB` | pinned host-RAM tier for K/V pages | off | identity under the scheduler passed (40 agents x 4K) |
| `HOUSHO_PREFIX_WAIT=1` | single-flight evaluation of a shared prompt prefix (section 3.13) | off (0) | GPU: every failure case passes at 16 contexts and the 30-cell grid (prefix 2K-32K x 1-256 contexts) evaluates the prefix exactly once with replies equal to the uncached run (greedy; all contexts where the uncached run was made in full, otherwise its first 8 / 4 / 2 / 1). Default not changed at the time of writing |
| `HOUSHO_DECODE_BATCH`, `HOUSHO_STEP_BUDGET_MS`, `HOUSHO_SCHED_AGING`, `HOUSHO_SCHED_MAX_WAIT_S`, `HOUSHO_MAX_ACTIVE` | row selection and admission policies | off | CPU tests only; every policy number is SIMULATED |
| `HOUSHO_GRAPH` | CUDA step graph | not wired for Muse | **not built, by measurement**: the most a graph could gain is 0.5-4.9 % of a decode step and 0 % of a prefill chunk, below the registered ~5 % (section 5.1) |
| `HOUSHO_MUSE_STEP_STATS=1\|2` | step statistics and the CUDA graph probe (launch counts, host time of the launches, one step replayed as a graph) | off | measuring tool only |

Old model (`docs/speed-config-20261223.md` on `speed`; `docs/vcm3-milestone-20261224.md` on `vcm2`):

| switch | effect | default | verification status |
|---|---|---|---|
| `HOUSHO_ROUTER_NT=auto`, `HOUSHO_MOE_GROUP_SCAN=1`, `HOUSHO_Q8_NB=auto`, `HOUSHO_GDN_DIRECT=4`, `HOUSHO_IDX_BUCKET=64` | fused router sums, parallel grouping scan, dense products without surplus blocks, in-place state update, bucketed indexer grids | off | same logits hash in all 54 runs of a batch size |
| `HOUSHO_GRAPH=1` | one step captured as a CUDA graph | off | **failed identity** in the integration check (section 5) |
| `HOUSHO_STATE_SEATS` | recurrent states on fewer GPU buffers than agents (VCM3) | unset | 1,024 / 1,024 agent-turns identical at 256 agents on 32 seats |
| `HOUSHO_ATTN_KERNEL=v1` | first attention kernels | tiled kernels | bitwise identical logits |
| `HOUSHO_GDN_CHUNK` | chunk-wise delta rule | off | no speed-up; not enabled |

## 2. Results at a glance

### 2.1 Headline numbers

All MEASURED, one run each unless stated. Muse: `docs/muse-glimmer-status.md` section 4 (`muse-int`). Old model:
`README.md`, `docs/roadmap-400.md` (`main`), `docs/vcm3-milestone-20261224.md` (`vcm2`).

| quantity | condition | Muse Glimmer 1.5 30B | old model (Qwen hybrid) |
|---|---|---|---|
| pure decode, COLD | 64 rows, context 2,048 / 8,192 / 32,768 | 909 / 767 / 468 tok/s | not measured at 64 rows in this form |
| pure decode, COLD | 32 rows, context 8,192 | 474 tok/s | 339 tok/s default, 352 with all kernel switches (unthrottled, `README.md`) |
| pure decode, COLD | 128 rows, context 2,048 / 8,192 | 1,074 / 902 tok/s (clock dropped during the cell) | - |
| pure decode, STEADY-STATE HOT | sustained minutes | 592-650 tok/s (64 sequences, context 2,048 -> 5,721, 360 s; first 30 s 876) | 416.8 tok/s over six minutes (128 synthetic agents, contexts below 768 positions) |
| prefill, one sequence | chunk at position 0 / 8,192 / 32,768 | 1,699 / 1,042 / 549 tok/s (1,024-row chunks, slightly throttled) | 708-811 tok/s (1.2-1.4 ms per token) |
| trace replay (synthetic, shape of recorded agents), HOT | 27 / 54 / 108 sessions | 133.0 / 158.1 / 187.1 generated tok/s (ring on) | - |
| real agent load, HOT | 8 agents, context budget 12,000 | 67.8 tok/s wall, 3 of 8 solved | 51.3 tok/s wall, 2 of 8 solved |
| real agent load, HOT | 16 agents, budget 12,000 | 71.5 tok/s wall, 2 of 16 | 70.7 tok/s wall, 5 of 16 |
| real agent load, HOT | 8 agents, budget 48,000 (four runs) | 59.8-63.1 tok/s wall, 4 of 8 in each | - |
| capacity, sequences with private pages in a 61.57 GiB pool | 8,192 / 32,768 / 65,536 positions | 336 / 124 / 67 (ring on) | 64 sequence slots beside a 12 GiB pool; 128 slots failed at start before VCM3 |
| logical agents on the GPU | synthetic | 256 x 8K accommodated, 0 errors, not at a practical speed | 256 agents on 32 state seats, 158.8 tok/s, bit-identical |
| simultaneous start on a common prefix, HOT, greedy, `HOUSHO_PREFIX_WAIT=1` (default off) | 64 agents x 2K / 256 x 16K / 256 x 32K | all started after 6.3 s (uncached 124.6 s) / 52.7 s / 95.6 s (uncached runs of the last two not made); 99.2 % / 99.4 % of the submitted prompt rows not evaluated | - |
| **cooperative workload, NOT Terminal-Bench** (section 3.14): 32 workers on one repository, HOT, official sampling, ONE run per arm, arms not thermally matched | 8K common + 128 / 512 / 2,048 private tokens: wall of the cell per completed assignment, independent start -> preload and fork | 10.36 -> 1.60 s (6.5x) / 10.89 -> 2.11 s (5.2x) / 13.15 -> 4.28 s (3.1x); 32 of 32 succeeded in both arms; ratios ARITHMETIC on two MEASURED values; repeats queued | - |

The two models are different weights with different sampling settings and different agent prompts; the pairs of
real-agent runs follow the same protocol but are one run each and do not establish a difference in solving ability.

### 2.2 Before -> after, where a same-condition baseline exists

| optimisation | condition | before | after | ratio | kind, source |
|---|---|---|---|---|---|
| scalar linears -> Tensor-Core tile kernels | all linear layers of one decode step, 1 row | 34.7 ms | 14.4 ms | 2.4x | MEASURED, `results/muse-tc/74_scalar_speed.sh.log`, `79c2_tc_final2.sh.log` (`muse-int`) |
| | 8 rows | 96.0 ms | 15.9 ms | 6.0x | same |
| | 16 rows | 176.3 ms | 23.2 ms | 7.6x | same |
| | 32 rows | 331.2 ms | 33.6 ms | 9.9x | same |
| | 64 rows | 638.6 ms | 39.5 ms | 16.2x | same |
| one matrix (`ffn_up`), 512 tokens | microbenchmark | 5.29 TFLOPS | 126.5 TFLOPS | 24x | MEASURED, `results/muse-tc/79c_tc_dispatch.sh.log` |
| stored blocks -> tile layout | device bytes of the layer matrices | 13.18 GiB | 12.45 GiB | 0.94x | MEASURED (engine allocation report), `74_scalar_speed.sh.log` vs `79c2_tc_final2.sh.log` |
| reference attention -> fast attention | decode 64 rows x 2,048, attention of all layers | 418.9 ms | 19.9 ms | 21x | MEASURED, `results/muse-attn/95_attn_grid_ref.sh.log`, `94_attn_grid_fast.sh.log` |
| | same cell, whole step | 124.5 tok/s | 555.2 tok/s | 4.5x | same |
| | decode 64 rows x 8,192, whole step | 77.3 tok/s | 498.4 tok/s | 6.4x | same |
| | prefill chunk 0..2,047 (1,024 rows) | 265.6 tok/s | 1,301.7 tok/s | 4.9x | same |
| | prefill chunk 7,168..8,191 | 84.4 tok/s | 911.4 tok/s | 10.8x | same |
| single K/V pool -> ring | sequences of 8,192 positions in 61.57 GiB | 151 | 336 | 2.2x | MEASURED, `results/muse_glimmer/kv_ring/cap_*.log` |
| | 32,768 positions | 37 | 124 | 3.4x | same |
| | 65,536 positions | 18 | 67 | 3.7x | same |
| | 2,048 positions | 606 | 588 | 0.97x | same (two pools cost a little when nothing can be released) |
| context budget 12,000 -> 48,000 | real agents, 8 concurrent: re-prefill share of wall time | 25.4 % | 7.2 % (A1), 7.8 % (A2) | 0.3x | MEASURED / DERIVED, not a controlled pair; `results/muse-int/*/_analysis/*.time_budget.md` |
| | re-evaluated share of prompt rows | 54.4 % | 28.9 % (A1), 25.6 % (A2) | 0.5x | same, `docs/muse-glimmer-status.md` 4.7 |
| uncached start -> single-flight prefix (`HOUSHO_PREFIX_WAIT=1`, default off) | 64 agents at once, 2,048 common tokens: time until every agent has its first token | 124.6 s | 6.3 s | 19.9x | MEASURED, hot, greedy, one run; `results/muse-int/singleflight/grid.csv` (`muse-int`) |
| | 32 agents, harness system prompt (3,160 tokens) | 77.9 s | 6.1 s | 12.7x | same |
| | 8 agents, 8,192 common tokens | 56.0 s | 8.8 s | 6.3x | same |
| | 64 agents x 2K: prompt rows evaluated | 135,294 | 6,270 | 0.046x | same (row counters) |
| | 256 agents x 16K: prompt rows evaluated | 4,211,198 submitted (uncached run NOT made; that it evaluates all of them is ARITHMETIC) | 33,278 | 0.008x | MEASURED after, ARITHMETIC before; same file |
| | 256 synthetic agents x 8K, 8 turns each: generated tok/s over the wall time | 158.7 (210 of 256 finished) | 204.7 (256 of 256) | 1.29x | MEASURED, hot, one pair; `docs/muse-glimmer-status.md` section 5, `docs/muse-duplication-census.md` 2(a) (`muse-int`) |
| independent start -> preload and fork, **cooperative workload (NOT Terminal-Bench; section 3.14)**, official sampling, success 100 % in both arms | 32 workers, 8,192 common + 128 private tokens: wall of the cell per completed assignment | 10.36 s | 1.60 s | 6.5x | MEASURED, hot, ONE run per arm, thermal state not controlled across arms (repeats queued); `results/coop/summary.csv` (`muse-int`) |
| | same cell: prompt rows evaluated | 268,849 | 14,929 (automatic sharing without a parent: 14,929) | 0.056x | same (row counters) |
| | 32 workers, 8,192 common + 512 private tokens: wall per completed assignment | 10.89 s | 2.11 s | 5.2x | same |
| | 32 workers, 2,048 common + 2,048 private tokens: wall per completed assignment | 4.82 s | 3.26 s | 1.5x | same (the gain shrinks with the private part: dedup ratio 0.47) |
| | 64 workers, 2,048 common + 128 private tokens: wall per completed assignment | 2.55 s | 0.66 s | 3.9x | same |
| old model: first -> tiled attention kernels | prompt of 8,192 tokens | 570 tok/s | 817 tok/s | 1.43x | MEASURED, `docs/attention-kernels.md` (`main`) |
| old model: kernel switches | pure decode, 32 sequences at 8,192 | 94.46 ms | 90.94 ms | -3.7 % | MEASURED, `docs/speed-config-20261223.md` (`speed`) |
| old model: kernel switches | real agents, 32 concurrent (27 ran) | 81.3 tok/s wall | 88.4 tok/s wall | 1.09x | MEASURED, one pair, `docs/roadmap-400.md` |
| old model: runs of one sequence in prefill | prompt evaluation | 25.7 tok/s | 746 tok/s (runs of 1,024) | 29x | MEASURED, `README.md` (`main`) |
| old model: restore instead of re-evaluating | 65,536-position context | 111.96 s | 102.3 ms | 1,094x | MEASURED, `docs/virtual-context-memory.md` (`main`) |

The scalar and Tensor-Core step profiles were taken at a context of about 1,000 positions with the reference
attention; the grid of Figure 4 is at 2,048 and more with the fast attention. The rows above compare like with like.

### 2.3 Targets that are NOT met

From `docs/muse-glimmer-status.md` section 5 (`muse-int`), by measurement only:

* Pure decode 800 tok/s **hot**: not met (592-650 at 64 x 2K-6K; 517 at 128 x 8K). At 65,536 positions: 199-356, not met.
* Prefill 2,000 tok/s: not met (1,595-1,699 cold at position 0; 520-700 rows/s hot inside the scheduler with real agents).
* Real agent load 200 / 300 / 400 tok/s: **none met** (60-72 tok/s with 8-16 agents; 130-187 in trace replay).
  The generated tok/s of the cooperative workload (section 3.14; up to 462 in one fork cell) are **not** real-agent
  rates and do not count towards these targets: one prompt and one short reply per worker, no tools, and a
  workload built to share. On independent Terminal-Bench tasks the dedup ratio was 0.11.
* Re-prefill below 10 % of prompt rows: not met (17-29 % at budget 48,000).
* 256 agents x 8K resident on the GPU: accommodated, **not at a practical speed** (0.65 tok/s per agent, p50; with
  the single-flight prefix wait, default off, 204.7 tok/s hot = 0.82 per agent).
* 1,024 logical agents: not attempted.
* Old model (`README.md`, `docs/roadmap-400.md` on `main`): 800 and 1,000 tok/s pure decode not reached; 400 tok/s
  under real agent load not reached by the arithmetic of the road map even with every lever (360).

## 3. Techniques

### 3.1 The model, as far as the engine is concerned

![Figure 2](figures/engine-opt/fig2_muse_layers.png)

*Figure 2: layer pattern of Muse Glimmer and what each kind of layer keeps per position.*

Per token, a layer evaluates eight bias-free linear maps (Q, K, V, attention gate, O, FFN gate, up, down) over a
residual stream of 6,656, with RMSNorm before and after each branch. One layer has 483,917,824 weights; a prompt row
costs 50.33 GFLOP and a sampling row 53.02 (ARITHMETIC, `muse-study/speed-design.md` section 2). Layers `l % 4 == 3`
attend the whole context without positional encoding; the others attend the last 2,048 positions with RoPE
(`muse-study/official-model.md` section 2). There is no state besides K and V.

### 3.2 The Q4_K observation: one scale and one offset per 256 weights

**Problem.** A generic Q4_K super-block (144 B for 256 weights) carries eight sub-block scales and eight minima;
a general kernel has to decode sixteen 6-bit fields per block and treat 32-weight groups separately.

**Observation.** In the official file every one of the 108,802,304 super-blocks has all eight sub-block scale codes
equal to 1 and all eight minima equal (MEASURED on all 418 matrices, `muse-study/transformers-reference.md`
section 2(a)). So

    w = d * q - c        q = 4-bit code 0..15,  d = fp16 scale of the block,  c = dmin * m (one value per block)

and a row of a product splits into two sums per block:

    y = sum over blocks b of ( d_b * sum_i(q_i * x_i)  -  c_b * sum_i(x_i) )

**What it enables.** (1) The inner sum has integer weights: the codes are exact in any float format, so the
weights contribute no rounding at all. (2) The second sum depends on the activations only and is computed once per
token and block, not once per output row. (3) Scale and offset are applied once per 256 columns in float32.
(4) The check is cheap: the loader counts blocks that are not of this form (`q4k_tc_nonuniform`) and every benchmark
log prints "blocks not of the one-scale form: 0".

**Relation to the trained weights.** The GGUF holds the trained INT4 codes and fp16 scales exactly (0 differing
codes, 0 differing scale bit patterns); only the additive constant is re-encoded, with a relative error of at most
1.8e-4 (MEASURED, same source). An earlier note gave 1.05e-4 from four tensors; the all-tensor figure supersedes it.

### 3.3 Fused dequantisation + Tensor-Core GEMM, without FP16 weights in VRAM

**Problem.** The scalar float32 kernels reach about 5 TFLOPS and are compute-bound from the first row
(MEASURED 4.5-5.3 TFLOPS on `ffn_up`). A library FP16 GEMM needs the weights expanded to FP16: 53 GB for this model
instead of 14.9 GB (ARITHMETIC, `speed-design.md` section 2), which would leave no room for K/V; expanding per step
into a scratch buffer costs two more bytes of traffic per weight.

**Idea.** Feed the 4-bit codes to the Tensor Cores directly. A warp reads the code words of 16 output rows as
stored, turns each nibble into the float16 value `q - 8` in registers, and uses them as the A operand of
`mma.sync m16n8k16` with float16 activations as B and a float32 accumulator. Nothing is written back to memory.

    for each super-block b (256 columns), for a tile of 16 output rows x 8 tokens:
        acc = 0                                             # float32 fragment
        for g in 16 column groups of 16, fixed order:
            A = codes_as_f16(code_words[b][g]) - 8          # exact: integers -8..7
            B = xh[tokens][b][g]                            # activations rounded to float16 once per step
            acc = mma(A, B, acc)                            # 16 chained mma per block
        u_b = fma(d_b, acc, -(e_b * s_b))                   # e_b = dmin*m - 8 d,  s_b = sum of the block's xh (float32)
        y   = y + u_b                                       # blocks in ascending order, float32

The conversion needs no table: the bit pattern of the float16 number `1024 + q` is `0x6400 + q`, and
`(1024 + q) - 1032 = q - 8` is exact (`src/native/cuda/q4k_tc.cu`). A small preparation kernel rounds the
activations to float16 and forms the block sums (`q4k_tc_prep`: 0.007 ms for 1 token, 0.062 ms for 1,024, MEASURED).

**Measured** (`results/muse-tc/79c_tc_dispatch.sh.log`, `ffn_up`, 6,656 -> 19,968, one run; Figure 3 right):

| tokens | scalar TFLOPS | fused tile kernel TFLOPS | ms (tile) | cuBLAS FP16 on expanded weights (yardstick) |
|---:|---:|---:|---:|---:|
| 1 | 1.55 | 4.27 | 0.062 | 1.57 |
| 8 | 4.51 | 31.2 | 0.068 | 12.0 |
| 16 | 4.68 | 42.3 | 0.101 | 23.5 |
| 32 | 4.82 | 64.7 | 0.132 | 47.9 |
| 64 | 4.94 | 111.2 | 0.153 | 94.1 |
| 128 | 5.11 | 111.9 | 0.304 | 169.3 |
| 512 | 5.29 | 126.5 | 1.076 | 226.8 |
| 1,024 | 3.56 | 127.2 | 2.140 | 222.4 |

The tile rows of this log ran while the clock fell from 1,380 to 1,305 MHz. Another run of the same kernel
(`79_tc_gemm_bench5.sh.log`, variant `big/nb8/w16/a/rp`) gives **138.2 TFLOPS at 1,024 tokens** and 0.062 ms at one
token; the status document quotes that one. Up to 64 tokens the fused kernel is faster than cuBLAS on expanded
weights, because one pass over 4.25-bit weights is what bounds a small batch; from 128 tokens on cuBLAS is 1.5-1.8x
faster in TFLOPS, at 3.8 times the weight memory (2 B against 0.53 B per weight) and without batch invariance
(its rows differ with the batch size in most cells of the log).

![Figure 3](figures/engine-opt/fig3_linears.png)

*Figure 3: left, all linear layers of one decode step; right, one matrix by batch size.*

**Correctness.** Against a float64 product, the fused kernel has a relative RMS error of 2.07e-4 with float32
activations and 1.08e-7 when the reference uses the same float16-rounded activations: the whole difference to the
scalar family is the rounding of the activations (MEASURED, same log). In the whole model, `tc` gives the same
159-token greedy sample as `scalar` and passes the limits of section 4.

**Limits.** Activations above 65,504 in magnitude would overflow float16 (a diagnostic, `q4k_tc_max_abs`, exists);
rows must come in multiples of 16; the kernel requires the one-scale form of section 3.2.

### 3.4 Load-time weight re-layout (tile layouts)

**Problem.** In the stored layout a warp that owns 16 output rows gathers its operands from 16 separate 144-byte
blocks per super-block, and decodes two fp16 values and two 6-bit fields per row and block.

**Idea.** Reorder at load, once, on the GPU: for each (row tile of 16 rows, super-block) store 512 code words
interleaved so that a warp's load is 32 consecutive words, followed by `d` and `e` of the 16 rows as float32:
544 words per tile and block = 4.25 bits per weight instead of 4.5. Codes and scales are copied, not recomputed, so
the quantisation information is preserved exactly and results are bit-identical to the stored layout.

**Measured.** `ffn_up` occupies 70.6 MB instead of 74.8 MB and is rebuilt in 0.29 ms; the layer matrices of the
model 12.45 instead of 13.18 GiB; one token costs 0.062 instead of 0.075 ms, 1,024 tokens 2.14 instead of 2.20 ms
(`79c_tc_dispatch.sh.log`, rows "tc (disp/tile)" against "tc (dispatch)"). The tags `muse-tc-tile-v1` and
`muse-tc-tile-v2` mark the whole-model runs with the tile layout as default and with the refined dispatch; both
report logits identical to the first Tensor-Core run (`muse-tc-fused-v1`).

**Limit.** With `keep_stored = false` the scalar family cannot run on the matrix (`HOUSHO_MUSE_TC_LAYOUT=both`
keeps both for comparisons).

### 3.5 Small-batch and large-batch kernels

One arithmetic, several tilings (`q4k_tc_default_tiling`, a function of the matrix shape and the token count only):

| tiling | used for | structure |
|---|---|---|
| block terms (`terms`) | up to about 16 tokens | several warps per row tile each compute the terms `u_b` of a range of super-blocks; one warp adds them in ascending order. More warps read the matrix at once: with few tokens the read of the weights is what takes the time |
| large tiling (`big`) | more tokens | a block of 8-16 warps holds its rows and the activations of one super-block in shared memory, fetched with `cp.async` into two alternating buffers one block ahead; 64 or 128 tokens per pass over the matrix |

The dispatch was tuned on 17 token counts and 5 matrix shapes on both layouts with 0 invariance failures (commit
`b390bd9` of `muse-tc`). Variants with 18-20 warps or two barriers per block gave no gain (119-129 TFLOPS at a
throttled clock, `79d_tc_probe4.sh.log`), and a 21-warp variant is refused by the launch.

### 3.6 The batch / chunk bit-invariance rule

**Rule.** The logits of a position are a function of that sequence's tokens only: not of how many other rows share
the step, of the row's index in the batch, of how a prompt is cut into chunks, or of which tiling a launch uses.
Without it, a fork does not continue like its parent, a replay is not comparable with its reference, and no reuse
optimisation can be checked by identity.

**How the kernels keep it.** Each (output row, token) pair has one fixed chain of operations: the 16 `mma` of a
block in a fixed order with a fixed assignment of columns to operand slots, row `o` always in row `o % 16` of the
operand, blocks added in ascending order in float32. The tiling only decides which warp computes which pair. The one
hardware property relied on is that an element of an `mma` result depends only on its own operand row, column and
accumulator; the microbenchmark checks it on real tensors (a token alone, in batches of every size, at other
indexes, reversed and scattered batches, across all tilings: "0 tokens differ"). Norms add squares in a fixed
per-thread order and a fixed tree; attention adds the weighted V rows in position order.

**Why split-K and similar are separate paths.** Cutting the column sum into segments computed in parallel
(`HOUSHO_MUSE_TC_SEGMENTS=1`) changes the order of the float32 additions and therefore the bits. It is still
invariant in the sense above (the segmentation is a function of the row length only), but it is *another
arithmetic*: it is fixed per process, never chosen per step, and kept behind a switch for benchmarks. The same holds
for the `flash` attention (section 3.7) and, in the old engine, for the chunk-wise delta rule.

**Checked** (`results/muse-int/slot_logs/3r0_int_core_ring_default.sh.log`): chat prompt in 64-row chunks, 333-row
chunks and token by token: 957 / 957 positions with all 202,048 logits bit-identical; long prompt 2,675 / 2,675;
a sequence beside two others and as one of 8 then 4 sequences per step: bit-identical in every case.

### 3.7 Attention kernels

**Problem.** After the linears, the reference attention kernel took 82.5 % of a 64-row decode step
(235.4 of 285.5 ms, MEASURED, `results/muse-tc/79c2_tc_final2.sh.log`). Each of the 32 query heads read K itself,
twice (maximum pass, weight pass), one row per thread, and V once with a page-table lookup per element: 24.6 kB of
traffic per position and layer, 96 % of it duplicated (ARITHMETIC, header of `src/native/cuda/muse_attn.cu`).

**Ideas.**

* **GQA sharing.** 16 query heads use the same K/V head. A block serves the 16 query heads of one K/V head for one
  row: page by page (64 positions) it copies the page's K rows into shared memory once (transposed, so that the
  score threads read without bank conflicts) and computes the scores of all its heads; a thread carries several
  heads, so one K value is loaded once for several products. Traffic falls to 1.5 kB per position and layer.
* **Dedicated local kernel.** In the 39 window layers a row reads at most 33 pages (2,048 positions): a bounded
  amount of work that stays in cache; its cost does not grow with the context (14.9 ms at 64 rows at every context).
* **Global layers without positional encoding.** The 13 full layers have no rotation, so K is stored as normalised
  and their cost is linear in the context: 5.0 / 18.1 / 71.4 / 256.1 ms at 2K / 8K / 32K / 65K for 64 rows.
* **Workspace against streaming.** The softmax needs the exact maximum before the first weight. The streaming form
  computes the scores twice inside one block. The split form keeps the scores of the step in a workspace so that
  chunks of a long row run in parallel on all SMs, then sums page by page in position order: the same operations on
  the same values in the same order, bit-identical to streaming. Steps whose scores exceed the workspace (rows x 32
  heads x positions x 4 B; default 272 MiB) fall back to streaming.
* **Flash variant.** Online softmax over pages with 512-position segments merged: K and V are read once. It is
  another summation order and therefore other bits.

**Measured** (COLD, forks, `results/muse-attn/9{4,5,9}_*.log`, before the tile layout; one run each):

| cell | reference: attention ms, step tok/s | fast | flash |
|---|---|---|---|
| decode 1 x 2,048 | 50.6 ms, 11.5 | 4.5 ms, 24.1 | 3.8 ms, 24.5 |
| decode 64 x 2,048 | 418.9 ms, 124.5 | 19.9 ms, 555.2 | 14.5 ms, 583.8 |
| decode 64 x 8,192 | 732.6 ms, 77.3 | 33.1 ms, 498.4 | 23.7 ms, 538.4 |
| decode 32 x 32,768 | not run | 62.4 ms, 230.9 | 33.2 ms, 292.8 |
| prefill chunk 31,744..32,767 | not run | 1,648 ms, 415.0 tok/s | 1,119 ms, 545.7 tok/s |

**Correctness.** `fast` is byte-identical to the reference kernel on all three validation prompts (0.000000
difference over all 202,048 logits) and gives the identical greedy sample. `flash` passes the same limits against
reference B on the short and chat prompts but reaches a maximum of 0.689 on the long prompt (limit 0.5) and differs
from `fast` by up to 1.0 at one position (`98_attn_core_flash.sh.log`): **experimental, not validated, not default**.

**Limits.** With the default workspace, 128 x 32,768 and 64 / 128 x 65,536 fall back to streaming and are slow
(433, 199, 266 tok/s); with 1,100 MiB they reach 545, 308, 356 tok/s (MEASURED). The default was not changed because
the equality of the two kernels at those sizes has not been checked.

### 3.8 Whole-step result

![Figure 4](figures/engine-opt/fig4_decode_grid.png)

*Figure 4: pure decode by rows per step and context, COLD, with the steady-state range marked separately.*

Components of a 64-row step, ms (MEASURED, `docs/muse-glimmer-status.md` 4.2): linears 39.6, RMSNorm 3.9, float16
preparation + SiLU 3.2, head 1.7, host 1.3, window-layer attention 14.9, the 13 full layers 5.0 at 2K to 256.1 at
65K. Sequences with distinct pages run within 2 % of forks: sharing saves memory, not time.

![Figure 5](figures/engine-opt/fig5_prefill.png)

*Figure 5: prefill rate on the bench and inside the scheduler.*

### 3.9 Paged K/V, copy-on-write fork, prefix snapshots

**Problem.** Agents fork (subagents, thought branches), share a long system prefix, and return after tool calls;
evaluating a shared prefix once per agent, or copying K/V on a fork, would dominate.

**Implementation** (`include/housho/native/cuda/kv.h`, both backends). K/V rows live in reference-counted physical
pages of 64 positions, reached through one page table per sequence slot.

    fork(src, dst):   copy the page table, add a reference per page          # no row is copied
    append(slot):     if the last page is shared -> private copy of the rows written so far (copy on write),
                      enqueued on the stream before any kernel that can read the new page;
                      the device page-table entry changes after the copy is enqueued
    snapshot:         a fork into a slot that is not stepped

A full page is immutable. A request may name a prefix length; when prefill reaches it the sequence is parked as a
snapshot (hash of the token ids to find it, token-by-token comparison to accept it), and later prompts with the same
start begin from a fork.

**Measured.** Old model: a fork call takes 23-32 us (`README.md`, `main`). Muse, real agents: 2,415 of the
2,501-2,854 tokens of a first prompt are identical across sessions and are served from the snapshot (7 of 8 and
15 of 16 sessions; 68 hits, 1 miss including rebuilds). Fork, copy on write, eviction and return: 16 + 16 steps with
logits bit-identical to the original's (`3r0_int_core_ring_default.sh.log`).

### 3.10 Ring K/V: two pools, pages owned by reference

![Figure 6](figures/engine-opt/fig6_ring_kv.png)

*Figure 6: capacity with and without the ring, and the lifetime of window pages.*

**Problem.** With one pool every position costs 53,248 B for ever, although 39 of 52 layers will never read a
position again once it is 2,048 behind: 18 sequences of 65,536 positions fill 61.57 GiB.

**Idea.** Two `KvManager` objects: a global pool (13 planes, 851,968 B per page) that keeps everything, and a local
pool (39 planes, 2,555,904 B per page) with a window. Nothing is ring-indexed: pages are released, not overwritten.

* **Ownership by reference.** The owners of a page are the slots whose page list holds it: live sequences and
  parked snapshots alike. `trim(slot)` drops *this slot's* reference to every leading page whose 64 positions are
  all older than `length - 2,047`; a page returns to the free list only when its last reference goes.
* **Forks and snapshots.** A fork copies the page list and the trim point and shares exactly the pages the parent
  still holds. A snapshot at length n holds the pages of its own window: everything a sequence restored from it can
  ever read in these planes. Copy on write is unchanged (only the partial last page is ever written).
* **No truncation.** A slot cannot be shortened after a trim; going back is done by forking a snapshot taken there.
* **Ordering.** Frees are ordered behind the kernels of the step that advanced the slot (stream order, events).
* **Strict page table.** Device entries of pages a slot does not hold are -1, so a debug kernel can verify before
  every step that a step reads held pages only.

**Measured capacity** (`results/muse_glimmer/kv_ring/cap_<ctx>_ring<0|1>.log`, pool 61.57 GiB, one run per cell):

| positions per sequence | sequences, one pool | sequences, ring | bytes per sequence, one pool | ring | B per position, ring |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 606 | 588 | 109,051,904 | 109,051,904 | 53,248 |
| 8,192 | 151 | 336 | 436,207,616 | 190,840,832 | 23,296 |
| 32,768 | 37 | 124 | 1,744,830,464 | 517,996,544 | 15,808 |
| 65,536 | 18 | 67 | 3,489,660,928 | 954,204,160 | 14,560 |

The split between the pools is fixed at start for a reference length (`HOUSHO_MUSE_KV_REF_CTX`); contexts much
shorter strand global pages, much longer strand local ones (`docs/muse-scheduler.md` section 2).

**"Reads only in-window pages" is a property of the memory, not a mask** (MEASURED, run `3i`, all 52 layers to
65,536 positions): from the device page tables before every step, the most pages one row read in one window layer
was 33 (bound 33; a step above it is refused); the local pool held 84 pages (215 MB) in total for the whole
sequence; 992 pages were freed and 977 reused. Older local K/V does not exist on the GPU.

**Correctness** (`docs/muse-glimmer-status.md` section 3; logs `results/muse-int/slot_logs/33`-`35c`, `3i`, `3p`):
7,270 / 7,270 positions bit-identical ring off / on with the page-table check and NaN poison on; a matrix of forks,
snapshots, copy on write, eviction to host and restore: 21,120 positions, 0 different, no leak; stress of 4,000
operations, 0 different; three negative controls fail as required; 5,700 greedy steps across window crossings
identical; 96 / 96 logits hashes at full depth to 65,536 equal to the clean ring-off run, no NaN; replay of
4 sessions x 12 turns with compactions identical. Speed is unchanged (replay of 27 sessions: 129.7 tok/s ring off,
133.0 ring on, one run each).

### 3.11 Host-RAM tier and eviction, with CUDA-event ownership rules

**Problem.** More contexts exist than fit; dropping one and evaluating it again costs seconds to minutes.

**Implementation** (`kv.h`; off unless `HOUSHO_KV_HOST_GIB` is set). A page is a handle that lives on the GPU, in
pinned host memory, or both; copies run on a separate transfer stream.

    GPU_RESIDENT -> EVICTING       copy to host enqueued, only after everything enqueued on the compute stream so far
    EVICTING     -> HOST_RESIDENT  the copy has completed; only then is the GPU page given back
    HOST_RESIDENT-> RESTORING      copy to a GPU page enqueued, after kernels that may still read its previous content
    RESTORING    -> GPU_RESIDENT   use(slot) makes the compute stream wait for that copy before any kernel of the step

* A page in transfer is never given to another handle and never read or written by a step ("no decoding on pages
  in transfer"): GPU pages leave through a pending list freed when their event has completed.
* A shared page is transferred once however many sequences share it; a full page keeps its valid host copy, so a
  second eviction costs no transfer.
* A step declares its sequences first: none of them can become a victim while the step is prepared. Admission of a
  step is exact (free pages + pages being freed + pages that evicting others frees), and a restore is all or nothing.
* A third tier (a file) takes the pages that have been in host memory longest.

**Measured.** Old model (`docs/virtual-context-memory.md`, `main`): restoring 65,536 positions (1,728 MiB) takes
102.3 ms against 111.96 s of prompt evaluation; all logit comparisons bitwise identical; transfers at roughly
17 GiB/s. Muse under the scheduler (run `3p1`: 40 agents x 4K, 3 GiB GPU pool + 6 GiB host, ring on, check and
poison on): same hash as the GPU-only run with auto-eviction (222 evictions, 156 restores) and with rotation every
64 tokens (377 / 365); generated tok/s 64.8 -> 61.8 -> 60.4 (hot, one run each).

**How it failed first** is in section 5 (partial restore; deadlocked prompts).

### 3.12 Scheduler: continuous batching and chunked prefill

One scheduler thread owns the GPU. Each step takes every decoding context (one token each) and fills the rest of
the pass with prompt rows in chunks, shared equally between prefilling contexts; commands are applied at step
boundaries (`docs/ARCHITECTURE.md`, `main`). Decoders and prompt rows share **one** forward pass, so every decoder
waits for the prompt rows of its step.

**Step-cost models** (t in ms; D decoding rows, P prompt rows):

| model, condition | fit | kind, source |
|---|---|---|
| old model, pure decode, unthrottled | 37.3 + 1.79 D | MEASURED fit of three points, `docs/roadmap-400.md` (`main`) |
| old model, prompt rows at 1,247 MHz | c about 1.9 per row (known only within 0.8-2.0) | ARITHMETIC, same |
| Muse, pure-decode steps of trace replays, HOT | (32.3 + 1.49 D), (34.5 + 1.23 D), (32.8 + 1.42 D) at 27 / 54 / 108 sessions | MEASURED fits, `docs/muse-glimmer-status.md` 4.5 |
| Muse, all steps of the same replays, HOT | (-18.6, 3.90, 1.21), (-34.7, 2.88, 1.16), (8.2, 1.99, 1.06) for (a, b D, c P); R2 0.93-0.96 | MEASURED fits, same |
| Muse, component tables by rows (linears, local attention, other, global attention per 1,000 positions) | `scripts/muse_step_cost.json` | MEASURED cells, ASSUMED to add for mixed passes; `docs/muse-scheduler.md` section 4 |

Reading for Muse: about 33 ms + 1.2-1.5 ms per decoding row + 1.1-1.2 ms per prompt row (hot); a 1,024-row prompt
chunk costs about 1.1 s during which every decoder waits. For the old model the fixed part dominated: with 8 real
agents two thirds of the GPU time was the per-step fixed cost (ARITHMETIC on a measured run,
`docs/engine-speed-plan.md` on `vcm3-speed`); an Nsight profile of one sequence shows it is GPU-side kernel time of
1,986 small launches (39.8 of 42.0 ms; the host had not issued the next kernel for only 0.05 ms per step), not host
launch overhead (MEASURED, `results/native_cuda/fixed_cost/b1_nsys_disp.breakdown.txt`, `vcm3-speed`).

**Policies studied** (`docs/muse-scheduler.md`, `muse-int`; **all SIMULATED**, 660 cells, old-model turn shapes):
FIFO admission widths, decode caps with fair rotation, time budgets per pass with decoders first, one aging order.
Finding: at a given number of agents the policies move **latency, not throughput**. At 256 agents (8K cap,
throttled) the default gives 184 tok/s with TTFT p95 373 s; a 400 ms budget with aging gives 168 tok/s with TTFT p95
219 s; a decode cap of 32 gives 148 tok/s with TTFT p95 73 s and TPOT p95 3.2 s. The simulator was 5-9 % low against
the two replays that exist. The old-model seat studies agree: tool-aware eviction is identical to the existing LRU
rule in every cell, and throughput is almost flat in the seat count (95 / 109 / 115 / 117 tok/s for 16 / 32 / 48 /
64 seats at 256 agents) (SIMULATED, `docs/scaling-next-steps.md` on `main`,
`docs/seat-count-and-work-conserving.md` on `sched-dev`). The switches are implemented default-off and tested on
the CPU only (35 checks: the tokens of every turn are identical under every policy).

### 3.13 Single-flight prefix wait

**Problem.** Agents submitted in the same instant all start evaluating the shared prefix before any of them has
parked it as a snapshot: in the 256-agent synthetic start every first prompt was evaluated in full.

**Idea** (`HOUSHO_PREFIX_WAIT=1`, committed default-off, `src/scheduler/scheduler.cpp` on `muse-int`): the first
context that evaluates a prefix is its creator; later contexts whose prompt starts with the same tokens wait and
fork from the snapshot. If the creator is cancelled, released, paused or out of memory the oldest waiter takes
over; a waiter held longer than `HOUSHO_PREFIX_WAIT_MAX_S` (60) goes on alone; waiters compare the prefix token for
token (the hash only finds it).

**Status** (`docs/muse-glimmer-status.md` sections 2 and 5, `muse-int`): `HOUSHO_PREFIX_WAIT=1`, **default 0**. The
census (`docs/muse-duplication-census.md` section 4) plans it "on by default once the GPU cases pass"; the cases
and the grid below have passed since, the default has not been changed, and the status document still lists the
GPU cases as queued. Everything below was run with the switch set by hand.

**Checks (MEASURED, one run each).**

* CPU, scripted engine: same output hash, prompt rows 38,944 -> 19,576; mock tests at 8 and 64 contexts and a
  sweep to 1,024.
* GPU identity pair (trace replay, 32 turns): output hash 2573084d0fbef319 with the switch off and on, prompt rows
  99,664 -> 67,384 (`results/muse-int/slot_logs/3s_int_synth256x8k_pfxwait.sh.log`).
* GPU cases, 16 contexts on the agents' 2,415-token prefix (`3zza_int_singleflight_cases.sh.log`): all pass.
  Plain sharing: 3,469 prompt rows evaluated instead of 39,694, wall 2.9 s instead of 25.0 s, every reply equal to
  the reference, the prefix stored once and nothing held after release. Creator cancelled, released or paused
  inside the prefix: one waiter takes over, the prefix is evaluated at most twice (5,453-5,884 rows). Time-out
  shorter than the prefix, and no snapshot slot: waiters go on alone, replies equal. One token different, the same
  tokens at another offset, nested prefixes: no false sharing. The 128-context cell of that run is INVALID (its
  switch-off run passed the test's 120 s deadline; `results/muse-int/singleflight/README.md`).

**Grid (MEASURED, one run per cell; `results/muse-int/singleflight/grid.csv` and `README.md` beside it, logs
`3zzb3`, `3zzb4`, `3zzb5_int_singleflight_grid_{a,b,c}.sh.log`, `muse-int`).** n contexts submitted in the same
instant, each = common prefix + 64-68 own prompt tokens, 16 tokens generated; prefix = the runtime's system prompt
(3,160 tokens with default options) or 2,048 / 8,192 / 16,384 / 32,768 tokens; n = 1, 8, 32, 64, 128, 256; 30
cells. Conditions that limit what the numbers mean:

* **Greedy decoding**: a numerical identity check, not agent sampling.
* **Hot GPU**: every block started at <= 68 C and ended at 83 C; the slot scripts declare the times hot-GPU times.
  The clock is logged only between blocks (1,410 MHz there), so throttling inside a block is not recorded. The
  uncached arm of a cell runs longer than the single-flight arm and is therefore hotter; the two are not separated.
* **The uncached (switch-off) run was made in full only** up to 64 contexts at 2K, 32 at the harness prompt, 8 at
  8K and 1 at 16K and 32K (pruned for time). Above that only its first 8 (harness prompt, 2K) / 4 (8K) / 2 (16K) /
  1 (32K) contexts were run, and **reply identity is checked on those contexts only**. For such cells no uncached
  time, row count or memory exists; this document gives none and no figure draws one.

Results:

* The common prefix was evaluated exactly once in all 30 cells (0 take-overs, 0 time-outs; n - 1 contexts waited
  and started from the snapshot), and every compared reply equals the uncached run's.
* **Start-up time (Figure 10).** 64 agents on a 2K prefix: all have their first token after **6.3 s instead of
  124.6 s (19.9x)**, both arms MEASURED; 32 agents: 4.2 s against 45.7 s; 8 agents: 1.6 s against 10.0 s. Harness
  system prompt: 32 agents 6.1 s against 77.9 s, 8 agents 2.5 s against 16.5 s. 8K prefix, 8 agents: 8.8 s against
  56.0 s. Without an uncached counterpart: 256 agents have all started after 19.9 s (2K), 24.4 s (harness prompt),
  32.2 s (8K), 52.7 s (16K) and 95.6 s (32K).
* **Prefill not computed (Figures 11 and 13).** At 16K x 256 agents 33,278 of the 4,211,198 submitted prompt rows
  were evaluated: 99.2 % of the prefill is not computed (row counters, MEASURED; the uncached run of this cell
  was not made, so its time is not known). At 32K x 256: 49,662 of 8,405,502 (99.4 %). The share 1 - evaluated /
  submitted is 84.8-87.3 % at 8 agents, 93.9-96.7 % at 32 and 96.5-99.4 % at 256, rising with the prefix length
  because every context still evaluates its own 64-68 tokens (ARITHMETIC on the two counters).
* **K/V (Figure 12).** With 256 contexts alive on a 16K prefix the global pool holds 0.65 GB and its
  `bytes_saved_by_sharing` counter reads 55.8 GB (98.8 % of the logical bytes); the local pool holds 1.39 GB with
  20.3 GB saved. At 32K x 256: 0.87 GB in use, 111.7 GB saved. "Saved" is the pool's count of references beyond
  the first, not a measured uncached allocation.
* **What it does not do.** One agent gains nothing, and the first agent of a group still pays the whole prefix:
  2.1 s for the harness system prompt, 15.3 s for 16K. The single 32K context took 50.8 s with the switch on and
  40.3 s with it off although both evaluate the same 32,832 rows: cause not examined (order and thermal state of
  the two arms are not in the log), so differences of that size between arms are not evidence.
* **Agent-shaped load (synthetic, hot, one pair; status section 5, census 2(a)).** 256 agents x 8K started at once
  with 8 turns each: 158.7 -> 204.7 generated tok/s over the wall time, 256 of 256 agents finished instead of 210;
  548,760 prompt rows (33 % of 1.67 M) were served from the snapshot instead of being evaluated.

![Figure 10](figures/engine-opt/fig10_singleflight_startup.png)

*Figure 10: time until every agent has its first token, 2K common prefix; uncached runs above 64 agents were not made
and are not drawn.*

![Figure 11](figures/engine-opt/fig11_singleflight_rows.png)

*Figure 11: prompt rows submitted and evaluated at a 16K prefix. Counts only: no uncached time exists above one
agent.*

![Figure 12](figures/engine-opt/fig12_singleflight_kv.png)

*Figure 12: global K/V pool at a 16K prefix, bytes in use and the pool's saved-by-sharing counter.*

![Figure 13](figures/engine-opt/fig13_singleflight_dedup.png)

*Figure 13: share of the submitted prompt rows not evaluated, all 30 cells except n = 1 (0 %).*

**Where it matters, and what duplication remains** (`docs/muse-duplication-census.md`, `muse-int`; real-agent
logs of 8-16 agents and the synthetic 256-agent replays; the census marks its own entries MEASURED, LOG or
THEORETICAL - LOG and THEORETICAL are ARITHMETIC in the marks of this document). The harness starts trials seconds
apart, so real runs rarely collide on the prefix: 0-4 duplicate evaluations per run, 0-1.9 % of the prompt rows
(MEASURED); a synchronized start always collides (33 % of the prompt rows in the 256-agent replay). Ranking of the
duplicated work between agents, largest first:

| # | duplicate | size | state |
|---|---|---|---|
| 1 | rebuilds after a stall | 5-10 % of wall at budget 48,000 with 8-16 agents, 18-26 % of prompt rows (MEASURED) | remaining |
| 2 | rebuilds at the context budget | 25 % of wall at 12,000 -> 2-4 % at 48,000 (MEASURED) | mostly removed by the larger budget |
| 3 | common prefix at a synchronized start | 33 % of prompt rows synthetic, 0-1.9 % real (MEASURED); 28.7 GB of K/V at 256 x 8K (ARITHMETIC) | removed with `HOUSHO_PREFIX_WAIT=1` (default off) |
| 4 | the same task text in several agents, beyond the declared prefix | <= 0.7 % of prompt rows, 562 tokens per extra attempt, < 0.1 GB (ARITHMETIC) | remaining, small |
| 4b | host-tier restores under rotation (more agents than fit) | 3,082 GB read back to the device in one 37-minute run of 512 agents x 8K (MEASURED); time share not separated | remaining |
| 5 | partial-page copy at a fork | <= 0.84 GB of device copies per run, < 1 s (ARITHMETIC) | left as it is |
| 6 | identical requests | none found beyond #4 | to be counted |

Tool results are not a duplicate of K/V but the largest block of prompt rows (65-70 % at budget 48,000).

### 3.14 Cooperative multi-agent workload: preload-and-fork and automatic prefix sharing

> **This is a purpose-built COOPERATIVE workload. It is NOT Terminal-Bench**, and no number of this section may be
> put beside a Terminal-Bench number in one table or figure (the contrast table at the end of the section is the
> only place where both appear, and only to say that they differ).
> **Every cell is ONE run on a hot GPU, and the thermal state is not controlled across arms.** Repeated
> measurements (at least 3 per cell, arm order rotated) are queued; until they exist, every time and every ratio
> below is a single observation, not an established effect size. The protocol registered on `muse-int` still says
> "one run per cell"; the repeats are not yet written into it.
> **Success was 100 % in every measured cell of every arm**, so the comparison is on computation only. It says
> nothing about a difference in solving ability between the arms.

**Sources** (all on `muse-int`, commit `932f90c`): `results/coop/summary.csv` (34 rows; no README beside it),
`benchmarks/coop/PROTOCOL.md` (registered 2026-12-25 before the first GPU run of it), `benchmarks/coop/README.md`,
`benchmarks/coop/coop_bench.cpp` (driver), `benchmarks/coop/data/SOURCE`, slot logs
`results/muse-int/slot_logs/3zzb6_int_coop_fork_a.sh.log`, `3zzb7_int_coop_indep_a.sh.log`,
`3zzb7a_int_coop_fork_a2.sh.log`, `3zzb8_int_coop_fork_b.sh.log`, `3zzb9_int_coop_indep_e.sh.log`.
`docs/muse-glimmer-status.md` (dated 09:30) still lists this workload as "registered, queued" and holds none of
its results.

**Question.** What does the engine gain when N workers work on ONE repository, each on a different assignment,
and all need the same common material? This is the case the fork and prefix mechanisms of sections 3.9 and 3.13
were built for; Terminal-Bench trials are independent tasks in separate containers and share only the system
prompt.

**Protocol** (`PROTOCOL.md`):

* **Repository.** Public llama.cpp (https://github.com/ggml-org/llama.cpp, MIT) at the pinned commit
  `15dd768f9eafca0a24d9e2e063876d8034019a57`, file hashes in `data/SOURCE`. Not a benchmark task and nothing from
  any benchmark task set. The material is the repository structure, an index of the public C API (237
  declarations, one per line), `README.md`, `AGENTS.md`, `include/llama.h`, `include/llama-cpp.h`,
  `docs/build.md`, `common/common.h`. The common context of length L is the system turn plus the first L tokens
  of that material (L = 2,048 / 8,192 / 16,384 / 32,768, written 2K / 8K / 16K / 32K).
* **Assignment.** 64 fixed assignments (`data/assignments.json`), each about a different function among the first
  64 of the index: "reply with exactly one line: the declaration of `f` as it stands in the index". Worker k of
  every cell gets assignment k. The answer is inside every common context (the driver refuses to run otherwise).
* **Private context.** Each worker also has P tokens nobody shares (128, 512 or 2,048: an excerpt of the same
  repository from behind every common context, different for every worker), then its assignment (about 60
  tokens).
* **Scoring (mechanical, fixed before the runs).** A worker succeeds if it ends its turn within 1,024 generated
  tokens and its user-visible answer, all whitespace removed, contains the expected declaration (return type,
  name, parameter list), all whitespace removed. "Completed" = ended its turn.
* **Arms.** `independent` = **independent start**: every worker starts alone with its assignment and private
  notes and brings the material into its own context after them, as a worker does that fetches the files itself;
  nothing can be shared. `fork` = **preload and fork**: a parent context evaluates the common part once, each
  worker is a copy-on-write fork of the parent (`Scheduler::create(parent)`, section 3.9) and receives its private
  notes and assignment. `auto` = **automatic sharing, no parent agent**: every worker submits common part +
  private notes + assignment at once and declares the common part as its prefix (prefix snapshot +
  `HOUSHO_PREFIX_WAIT=1`, the single flight of section 3.13). The assignment stands before the material in
  `independent` and after it in the other two; the protocol counts that difference as part of the approaches.
* **Settings.** Muse Glimmer 1.5 30B Q4_K, native engine of `muse-int`, ring on, 48 GiB pool, **official sampling
  (temperature 1.0, top_p 0.95, top_k 64)**, the template's default reasoning strength, seed (k + 1) x 7,919 for
  worker k in every arm, prefill chunk 1,024.

**What "wall per assignment" is** (`coop_bench.cpp`). The driver takes one clock reading `t0` before anything is
submitted (in the `fork` arm before the parent's preload), collects all N results, reads the clock again and
writes `wall_s_per_completed = wall / completed`: **the total elapsed time of the cell divided by the number of
completed assignments** (preload, every worker's prefill and all generation included). It is not a mean of
per-assignment completion times. The time at which each single assignment finished is not recorded (the
driver declares a `done_at` vector and never fills it), so **per-assignment p50 / p95 completion times are not yet
measured**; the only per-worker times in the data are the times to first token (p50, p95, maximum). "Generated
tok/s over wall" is generated tokens only, divided by the same wall time; prompt tokens are not in it.

**Thermal state and builds (from the slot logs).** Each slot script waited for 68 C once, then ran its cells back
to back; the samples taken every 60 s inside the scripts read 84-85 C with the SM clock between 675 and 1,275
MHz, and every script ended at 83 C. The first cell of a script therefore starts cooler than the others, the
arms ran in different scripts at different times, and a longer cell spends more of its time throttled: **none of
that is separated from the effect of the arm.** The `independent` cells at 128 private tokens and the `fork`
cells 2K x 8 and 2K x 32 ran on driver build `v16`, all other logged cells on `v18` (which frees the sequences
between cells; `3zzb6` stopped after two cells for that reason). No slot log of the `auto` cells is committed
(script `scripts/gpu_slot/int/3zzb9a_int_coop_auto.sh` is; its 12 cells are 5 in the CSV), so their thermal state
is not known.

**Cells in which both arms were run (MEASURED, one run per cell; `results/coop/summary.csv`).** Rows = prompt
rows the GPU evaluated in the cell; started = seconds until every worker had its first token, from the start of
the run, the parent's preload included; wall / assignment as defined above.

| common x workers, private | arm | prompt rows evaluated | all started, s | wall of the cell, s | wall / assignment, s | generated tok/s over wall | success |
|---|---|---:|---:|---:|---:|---:|---:|
| 2K x 8, 128 | independent | 18,058 | 10.97 | 20.22 | 2.528 | 98.2 | 8 / 8 |
| | fork | 3,730 | 2.46 | 12.23 | 1.529 | 187.4 | 8 / 8 |
| | auto | 3,730 | 2.39 | 12.17 | 1.522 | 188.3 | 8 / 8 |
| 2K x 32, 128 | independent | 72,241 | 52.16 | 69.97 | 2.187 | 94.1 | 32 / 32 |
| | fork | 8,785 | 6.16 | 31.19 | 0.975 | 293.1 | 32 / 32 |
| | auto | 8,785 | 6.03 | 31.21 | 0.975 | 292.9 | 32 / 32 |
| 2K x 64, 128 | independent | 144,511 | 139.1 | 163.3 | 2.552 | 79.8 | 64 / 64 |
| | fork | 15,551 | 10.99 | 42.42 | 0.663 | 462.4 | 64 / 64 |
| | auto | 15,551 | 15.66 | 54.07 | 0.845 | 362.7 | 64 / 64 |
| 8K x 8, 128 | independent | 67,210 | 79.10 | 89.87 | 11.23 | 19.4 | 8 / 8 |
| | fork | 9,874 | 10.18 | 23.04 | 2.880 | 101.5 | 8 / 8 |
| | auto | 9,874 | 12.10 | 25.48 | 3.185 | 91.8 | 8 / 8 |
| 8K x 32, 128 | independent | 268,849 | 314.7 | 331.5 | 10.36 | 17.7 | 32 / 32 |
| | fork | 14,929 | 19.46 | 51.11 | 1.597 | 171.7 | 32 / 32 |
| | auto | 14,929 | 21.26 | 52.91 | 1.653 | 165.9 | 32 / 32 |
| 2K x 32, 512 | independent | 84,529 | 57.77 | 74.34 | 2.323 | 82.6 | 32 / 32 |
| | fork | 21,073 | 15.05 | 36.40 | 1.137 | 233.2 | 32 / 32 |
| 2K x 32, 2,048 | independent | 133,679 | 141.8 | 154.3 | 4.821 | 35.9 | 32 / 32 |
| | fork | 70,223 | 70.04 | 104.4 | 3.262 | 80.2 | 32 / 32 |
| 8K x 32, 512 | independent | 281,137 | 338.9 | 348.6 | 10.89 | 15.4 | 32 / 32 |
| | fork | 27,217 | 39.32 | 67.38 | 2.106 | 117.6 | 32 / 32 |
| 8K x 32, 2,048 | independent | 330,287 | 411.0 | 420.8 | 13.15 | 13.4 | 32 / 32 |
| | fork | 76,367 | 106.2 | 136.9 | 4.278 | 56.0 | 32 / 32 |

**Ratios, independent start against preload and fork (ARITHMETIC: each is a quotient of two MEASURED values of
the table above, one run each).**

| common x workers, private | prompt rows, independent / fork | time until all started, independent / fork | wall / assignment, independent / fork | generated tok/s over wall, fork / independent |
|---|---:|---:|---:|---:|
| 2K x 8, 128 | 4.8x | 4.5x | 1.7x | 1.9x |
| 2K x 32, 128 | 8.2x | 8.5x | 2.2x | 3.1x |
| 2K x 64, 128 | 9.3x | 12.7x | 3.9x | 5.8x |
| 8K x 8, 128 | 6.8x | 7.8x | 3.9x | 5.2x |
| 8K x 32, 128 | 18.0x | 16.2x | **6.5x** | 9.7x |
| 2K x 32, 512 | 4.0x | 3.8x | 2.0x | 2.8x |
| 2K x 32, 2,048 | 1.9x | 2.0x | 1.5x | 2.2x |
| 8K x 32, 512 | 10.3x | 8.6x | **5.2x** | 7.6x |
| 8K x 32, 2,048 | 4.3x | 3.9x | 3.1x | 4.2x |

![Figure 15](figures/engine-opt/fig15_coop_wall.png)

*Figure 15: wall time of the cell per completed assignment in the nine cells where independent start and preload
and fork were both run. One run per cell, hot GPU, thermal state not controlled across arms.*

![Figure 16](figures/engine-opt/fig16_coop_rows.png)

*Figure 16: prompt rows evaluated per arm, same cells (row counters).*

How to read them:

* **The row counts are the firm part.** Independent start evaluates the common material once per worker (64
  times at 64 workers: 129,024 of its 144,511 rows at 2K x 64 are repetitions of the common part), preload and
  fork evaluates it once per cell. Row counters do not depend on the temperature.
* **The times are single observations.** Wall per assignment fell by 1.5x to 6.5x in these nine cells, most at a
  long common part with a short private part (8K x 32: 10.36 -> 1.60 s at 128 private tokens, 10.89 -> 2.11 s at
  512) and least where the private part is as long as the common one (2K x 32 with 2,048 private: 4.82 -> 3.26 s).
  The wall ratio is always smaller than the row ratio because generation is not shared.
* **The tok/s ratio is larger than the wall ratio because the arms did not generate the same number of tokens.**
  With the material placed after the assignment the independent workers generated 168-248 tokens each (mean per
  cell), the forked workers 240-307 (`mean_generated_per_worker`). Wall per assignment therefore charges the fork
  arm for more generated tokens and still comes out lower; tok/s over wall credits it for them. Neither is an
  equal-work comparison of the decode phase.
* **Success: 8 / 8, 32 / 32 or 64 / 64 in every cell of every arm, 0 errors** (all 34 rows of the CSV). No
  difference in success is shown, and with a task this easy none could be.

**Automatic sharing (MEASURED, five cells at 128 private tokens).** Without a parent agent, with only the prefix
declared and the single flight on, the scheduler evaluated **exactly the same number of prompt rows as preload
and fork in all five cells** (3,730 / 8,785 / 15,551 / 9,874 / 14,929) and the common part once
(`common_evaluations` = 1). All workers had started after 2.39 / 6.03 / 15.66 s at 2K x 8 / 32 / 64 and 12.10 /
21.26 s at 8K x 8 / 32, against 2.46 / 6.16 / 10.99 / 10.18 / 19.46 s for the fork arm. Wall per assignment is
within 0.5 % of the fork arm at 2K x 8 and 2K x 32, 3.5 % higher at 8K x 32, 11 % higher at 8K x 8 and 27 %
higher at 2K x 64 (0.845 against 0.663 s) although the rows and the generated tokens (19,614) are identical
there. The cause of that difference is not examined, and the thermal state of the automatic cells is not logged:
it is not evidence of a cost of the automatic path. Automatic sharing at 16K / 32K, at 8K x 64 and at longer
private contexts is not in the data.

**Private-context length (Figure 17).** The private part is evaluated by every worker in every arm, so the
shareable fraction shrinks as it grows. Dedup ratio (1 - prompt rows evaluated / logical prompt tokens, a ratio
of counters, fork arm, 32 workers) at 128 -> 512 -> 2,048 private tokens: **0.88 -> 0.75 -> 0.47 at 2K common**,
0.94 -> 0.90 -> 0.77 at 8K, 0.96 -> 0.93 -> 0.86 at 16K, 0.96 -> 0.95 -> 0.91 at 32K. The measured gain shrinks
with it: wall per assignment independent / fork is 2.2x -> 2.0x -> 1.5x at 2K x 32 and 6.5x -> 5.2x -> 3.1x at
8K x 32.

![Figure 17](figures/engine-opt/fig17_coop_dedup.png)

*Figure 17: dedup ratio of the fork arm at 32 workers against the private-context length.*

**Cells with the fork arm only (MEASURED, one run per cell). No ratio exists for them:** the independent arm was
not run at 16K and 32K, nor at 8K x 64 (0.5 M to 2.2 M prompt rows each; left out for GPU time, scripts for 8K x
64, 16K x 8 / 32 and 32K x 8 are queued). This document does not estimate the missing arm, and no figure draws
it.

| common x workers, private | prompt rows evaluated | parent preload, s | all started, s | wall / assignment, s | generated tok/s over wall | dedup ratio | success |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K x 64, 128 | 21,695 | 9.38 | 27.72 | 1.101 | 269.2 | 0.960 | 64 / 64 |
| 16K x 8, 128 | 18,066 | 22.82 | 25.92 | 5.068 | 50.8 | 0.864 | 8 / 8 |
| 16K x 32, 128 | 23,121 | 24.19 | 36.70 | 2.199 | 127.6 | 0.957 | 32 / 32 |
| 16K x 64, 128 | 29,887 | 22.36 | 46.88 | 1.518 | 194.6 | 0.972 | 64 / 64 |
| 16K x 32, 512 | 35,409 | 23.86 | 58.04 | 3.075 | 91.3 | 0.935 | 32 / 32 |
| 16K x 32, 2,048 | 84,559 | 24.66 | 145.5 | 5.520 | 42.6 | 0.857 | 32 / 32 |
| 32K x 8, 128 | 34,450 | 56.69 | 60.99 | 10.14 | 28.5 | 0.869 | 8 / 8 |
| 32K x 32, 128 | 39,505 | 58.50 | 74.79 | 3.686 | 80.6 | 0.963 | 32 / 32 |
| 32K x 64, 128 | 46,271 | 56.75 | 90.51 | 2.465 | 127.9 | 0.978 | 64 / 64 |
| 32K x 32, 512 | 51,793 | 58.22 | 104.8 | 4.547 | 56.5 | 0.951 | 32 / 32 |
| 32K x 32, 2,048 | 100,943 | 57.88 | 228.2 | 8.416 | 28.2 | 0.910 | 32 / 32 |

("Parent preload" is the time of the parent's evaluation of the common part; it is contained in "all started"
and in the wall time.) What the fork arm alone shows: the parent's preload is paid once and grows with the common
part (1.2-1.3 s at 2K, 8.1-10.7 s at 8K, 22.4-24.7 s at 16K, 56.7-58.5 s at 32K), so the first worker of a group gains nothing;
from 8 to 64 workers the time until all have started grows from 2.5 to 11.0 s at 2K and from 61.0 to 90.5 s at
32K (Figure 18).

![Figure 18](figures/engine-opt/fig18_coop_start.png)

*Figure 18: time until every worker has its first token, 128 private tokens. Independent start is drawn only
where it was run.*

**K/V memory (MEASURED pool counters, sampled while every worker still holds its context; GB = 1e9 bytes).**
"Saved" is the pool's count of bytes referenced again instead of allocated, as in section 3.13.

| cell, arm | global pool in use | global pool saved by sharing (share ratio) | local pool in use | local pool saved by sharing |
|---|---:|---:|---:|---:|
| 2K x 64, 128, independent | 2.12 GB | 0 | 5.40 GB | 0 |
| 2K x 64, 128, fork (auto: the same) | 0.50 GB | 1.75 GB (0.78) | 1.49 GB | 3.99 GB |
| 8K x 32, 128, independent | 3.67 GB | 0 | 2.70 GB | 0 |
| 8K x 32, 128, fork (auto: the same) | 0.33 GB | 3.49 GB (0.91) | 0.74 GB | 2.04 GB |
| 8K x 32, 2,048, independent | 4.49 GB | 0 | 2.69 GB | 0 |
| 8K x 32, 2,048, fork | 1.13 GB | 3.49 GB (0.75) | 2.78 GB | 0 |
| 32K x 64, 128, fork | 0.91 GB | 27.92 GB (0.97) | 1.51 GB | 3.97 GB |

In the global pool (13 full-attention layers, whole context) 8K x 32 workers hold 0.33 GB instead of 3.67 GB
(MEASURED in both arms). With 2,048 private tokens the local pool (39 window layers, last 2,048 positions) shares
nothing: each worker's window is filled by its own private tokens.

**Cooperative workload against Terminal-Bench: two different measurements.**

| | cooperative workload (this section) | Terminal-Bench real-agent runs (section 3.17) |
|---|---|---|
| what is measured | computation and time for N workers on ONE repository that all need the same material | throughput and solved tasks on INDEPENDENT tasks, one container per trial |
| task source | purpose-built: llama.cpp at a pinned commit, 64 one-line lookup assignments, mechanical scoring | Terminal-Bench 2.0 pilot tasks through Harbor, official definitions, limits and verifiers |
| tools, turns, compaction | none: one prompt, one reply of at most 1,024 tokens | tools in containers, many turns, context budget, rebuilds |
| what the workers can share | the whole common material (2K-32K tokens) | the system prompt only |
| dedup ratio (1 - physical / logical prompt tokens) | 0.47-0.98 in the fork cells, by construction of the workload (MEASURED) | **0.11** with 16 agents at context budget 48,000 (MEASURED, one run; `docs/muse-glimmer-status.md` section 5, run `3u`) |
| generated tok/s over wall | 28-462 in the fork cells; not a real-agent rate | 59-74 with 8-16 agents: the **real-agent targets of 200 / 300 / 400 tok/s are NOT met** (section 2.3) |
| solving ability | 100 % in every cell of every arm: not discriminating | development measurements on 8-16 tasks, not official scores |
| status | one run per cell, hot, arms not thermally matched; repeats queued | one run each (two pairs at budget 48,000) |

A gain in the left column does not transfer to the right one: independent tasks have little to share (0.11), and
the bottleneck there is the prefill of each agent's own tool output and rebuilds (section 6). The left column is
the upper end of what sharing can do when the workload is built to share.

### 3.15 Old model: virtual context memory and state seats, and why they do not apply to Muse

The old model keeps 58.6 MiB of recurrent state per sequence, so 128 sequence slots could not even start beside
the weights. VCM3 separates logical agents from physical state buffers ("seats"): states leave for pinned host
memory only when a buffer is needed, the scheduler rotates contexts through the seats.

**Measured** (`docs/vcm3-milestone-20261224.md`, `vcm2`; engine-level load, no tools; one run):

| logical agents on 32 seats | agent-turns identical to the reference | reference tok/s | seats tok/s | kept | max first-token wait |
|---:|---:|---:|---:|---:|---:|
| 64 | 256 / 256 | 193.7 | 191.9 | 99.0 % | 22.9 s |
| 128 | 512 / 512 | 180.5 | 172.7 | 95.6 % | 54.2 s |
| 256 | 1,024 / 1,024 | 169.9 | 158.8 | 93.5 % | 124.6 s |

A state swap is 3.26 ms out and 3.15 ms in (17.5 / 18.2 GiB/s); no prompt token is evaluated again because of an
eviction. Memory was also cut at the source: IQ3_S expert matrices are read as stored inside the Tensor-Core kernel
(engine allocation 68.27 -> 60.21 GiB) and the state is stored as float16 (112.5 -> 58.6 MiB) (`README.md`, `main`).

**Why none of this applies to Muse.** Muse has no recurrent state: `has_state()` is false, the adapter reports
`state_seats() = 0` whatever `HOUSHO_STATE_SEATS` says, and the scheduler's seat branches are dead
(`gpu_model.h`; audit in `docs/muse-scheduler.md` section 1). The three quantities the old model tied together
separate: logical agents (bounded by ids and K/V bytes anywhere), contexts resident on the GPU (bounded by the two
pools), decoding rows of a pass (bounded by time). What remains is K/V residency (sections 3.10, 3.11).

### 3.16 Agent side

* **Chat template exactness.** The engine renders the official template itself (framing tokens, system block,
  tool declaration, `to=` recipients, `<atem:...>` tool calls, stop on end-of-turn but not on end-of-message) and
  parses tool calls; a wrong byte here changes the prompt for every turn. CPU tests: `chat_format_test` 106 / 106,
  `native_chat_template_test` 12 / 12, golden agent prompts for both models (`docs/muse-glimmer-status.md` 1).
  The tokenizer from the GGUF metadata reproduces the reference tokenizer's ids on the three validation prompts
  (`muse-study/official-model.md` section 3). Sampling uses the official values (1.0 / 0.95 / 64).
* **Context budget.** The agent rebuilds its context when it passes `context_budget`. The default of 12,000 is an
  old-model setting; with it 45 of 61 (8 agents) and 79 of 104 (16 agents) compactions came from the budget, and
  25-28 % of the wall time was re-prefill. Budgets of 32,000 and 48,000 were then run (Figure 8, section 3.17).
* **Stall handling.** When the agent repeats itself the runtime issues a notice. Variant A rebuilds the context
  with the notice; variant B (`stall_append`) appends it and evaluates nothing again. The comparison and its
  outcome are in section 5.

### 3.17 Real agent load

![Figure 7](figures/engine-opt/fig7_real_agents.png)

*Figure 7: development measurements on pilot tasks, one run each; not official scores.*

Terminal-Bench 2.0 pilot tasks through Harbor, official task definitions, limits and verifiers unchanged, mode D,
20,000 generated tokens per session; all STEADY-STATE HOT (84 C). Sources: `summary.json` and `_analysis/` of
`results/official_benchmarks/dev_load_switches/load_default_p{8,16}` (`main`) and of `results/muse-int/agents/`,
`results/muse-int/stall/` (`muse-int`).

| run | agents, context budget | generated tok/s wall | solved | solved per GPU-busy hour | decode / new prefill / re-prefill, % of wall |
|---|---|---:|---:|---:|---|
| old model, default engine | 8, 12,000 | 51.3 | 2 of 8 | 4.13 | 56 / 12 / 12 |
| Muse `muse_p8` | 8, 12,000 | 67.8 | 3 of 8 | 8.74 | 45 / 25 / 25 |
| old model, default engine | 16, 12,000 | 70.7 | 5 of 16 | 8.99 | 41 / 24 / 24 |
| Muse `muse_p16` | 16, 12,000 | 71.5 | 2 of 16 | 4.48 | 37 / 33 / 28 |
| Muse `muse_b32k_p8` | 8, 32,000 | 58.9 | 2 of 8 | 5.27 | 52 / 30 / 12 |
| Muse stall A1 / A2 | 8, 48,000 | 61.0 / 62.9 | 4 / 4 of 8 | 9.98 / 10.55 | 63 / 25 / 7 and 60 / 30 / 8 |
| Muse stall B1 / B2 | 8, 48,000 | 59.8 / 63.1 | 4 / 4 of 8 | 11.05 / 10.64 | 56 / 27 / 4 and 65 / 28 / 4 |

![Figure 8](figures/engine-opt/fig8_time_budget.png)

*Figure 8: time budget of real-agent runs by context budget.*

The larger budget removes most of the re-prefill but generated tok/s over wall does not rise (61-63 against 67.8):
longer contexts cost time in the 13 full-attention layers, and prompt rows per second inside the scheduler fell from
678 to 581 / 524 (MEASURED). Solved per GPU-hour is higher in the four 48,000 runs (the same four tasks solved in
each), which two pairs of 8 tasks cannot establish as a difference in ability.

### 3.18 Precision arms: where the default loses accuracy and what removing the loss costs

![Speed x memory of every precision arm](figures/engine-opt/fig19_precision_speed_capacity.png)

*Figure 19: speed (worst of decode 1 / 8 / 32 / 64 rows and the 1,024-row chunk) against K/V capacity, both in
percent of the default; filled points pass every fixed accuracy limit on all six prompts. The goal corner
(90 %, 90 %) is empty.*

**Problem.** The default rounds twice to 11 significand bits: the input activations of every Tensor-Core product
(float16 for `mma`) and the stored K and V (float16 rows). Each is a relative error of about 1e-4, harmless at most
positions, but the exact model amplifies an early error up to 1e4 times at a few positions of long prompts. Against
a float64 pass of the same weights the default fails the fixed limits on five of six prompts (worst: max |dlogit|
3.57, top-1 99.40 % with 16 flips at reference margins >= 0.05, hidden error 2.1e-2). The default is unchanged by
this section: everything below is behind default-off switches, and the default's logits of every new binary were
compared bit for bit with the earlier dump.

**What is needed (ESTABLISHED on two prompts by leaving out one group of four layers at a time):** no small set
of sensitive layers exists. Layers 0..~27 are all needed: every product class, sliding and global layers, K and V.
Only the depth can be cut.

**Three arms.**

| | default (fast) | third configuration | high-precision arm |
|---|---|---|---|
| switches | none | `HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27` | `HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all` |
| products | float16 activations | layers 0..27 and the head: activations as two float16 terms in one launch | all layers so |
| K/V | float16 rows | layers 0..27: float16 + int8 residual with a float16 scale per position and head (1.5x) | two float16 planes (2x) |
| max abs dlogit, worst of 6 prompts (limit 0.5) | 3.57 | 0.091 | 0.089 |
| mean abs dlogit, worst prompt (limit 0.015) | 0.0169 | 0.0018 | 0.0001 |
| top-1, worst prompt; flips at margins >= 0.05 | 99.40 %; 16 | 99.90 %; 0 | 100.00 %; 0 |
| fixed limits | fails | passes on all six prompts | passes on all six prompts |
| decode step at 1 / 8 / 32 / 64 rows (2,048 prefix, cool card) | 100 % | 88 / 82 / 92 / 77 % | 87 / 76 / 92 / 69 % |
| 1,024-row prompt chunk | 100 % | 75 % | 66 % |
| sustained decode, 32 sequences, 83-84 C | 100 % (450 tok/s) | 91 % (408 tok/s) | 83 % |
| scheduler with an agent trace (`trace_replay`, 31,411 tokens, 83-84 C) | 100 % (137.7 s) | 87 % (158.8 s) | not run without check switches |
| K/V bytes per position | 53,248 | 69,144 | 106,496 |
| sequences at 8K / 32K / 64K, 61.57 GiB pool (ARITHMETIC) | 341 / 127 / 69 | 261 / 96 / 52 (77 / 76 / 75 %) | 170 / 63 / 34 (50 %) |

**How.**

* *Split products.* `x = hi + lo` with `hi = float16(x)`, `lo = float16(x - hi)`; the low terms are T more "tokens"
  of the same launch, so a matrix is read and its 4-bit codes converted once. Bit-identical to two launches.
* *K/V residual.* The float16 row stays where it is; `n = rint((x - float16(x)) / scale)` as int8 beside it, two
  layers per extra plane of the same page pool, scales in the pool's index plane. Pages, forks, copy on write,
  trims, eviction and the ring work on pages and are untouched. The attention of those layers is the Tensor-Core
  kernel with both terms in its products.

**Correctness of the third configuration** (slots 853, 855, 857): default bits unchanged; prefill in 1,024-row
chunks = one token per step on 626 / 626 positions; 64- and 333-row chunks, a sequence beside others, one of 8
sequences per step, fork with copy on write, eviction to the host tier and back: bit-identical in every case;
ring on = ring off; `trace_replay` with 4 agent sessions x 6 turns (3,503 steps, poison and page-table checks):
every session identical ring on / off, 0 errors, peak `memory.used` 23.1 GiB with a 24 GiB pool budget (a check
of the scheduler and the K/V machinery: the replay's greedy token hash is the same for the default and both
precise arms, so it does not test the arithmetic).

**The goal of 90 % speed and capacity is not met, and the limits are measured.**

* Speed: the products are 56 % of a default prompt chunk; a second Tensor-Core term in n layers costs
  `1 + 0.56 c n / 52`. 90 % needs `c n <= 10.3`; accuracy needs n = 28, so c <= 0.37. Measured c: 1.0 for the
  float16 low term (exact), 0.79 for an int8 low term inside the same launch (`HOUSHO_MUSE_TC_SPLIT_FORM=lo8`,
  built; it passes the two search prompts and fails a held-out prompt: max 0.61), TF32 inputs are no better than
  float16 (same 10 fraction bits, truncating, twice the instructions; probe on this card).
* Capacity: the residual needs all 8 bits for K and for V at every position of layers 0..27. Rejected by a fixed
  limit on at least one prompt: 6-bit residuals, K residual only, int16 rows (same bytes as the default),
  residuals of the global layers only for the most recent 2,048 positions.

**Negative results worth keeping** (all MEASURED): shallower depth (24 layers: max 0.70); int16 + scale K/V in any
mixture (passes the search prompts, fails the held-out Japanese prompt: 0.83-3.3); sparse residual correction of
the largest rounding errors (15 % of a row holds only 76-93 % of its rounding energy); per-row power-of-two
scaling (ARITHMETIC: float16 is already a floating format).

**Not measured:** agent task success under any arm (a different axis from numerical accuracy); speed at 8K / 32K
prefixes; capacity of the third configuration by filling a pool; prompts longer than 8,700 tokens.

![Prompt speed x accuracy of every precision arm](figures/engine-opt/fig20_precision_prefill_max.png)

The full study (tracing, interaction of the error sources, K/V matrix, layer sensitivity, linear variants, all metrics) is `docs/muse-precision-study.md` on branch `muse-prec`. None of these arms is the default; the default is unchanged pending real-task results.

## 4. Verification methodology

![Figure 9](figures/engine-opt/fig9_validation.png)

*Figure 9: the GPU engine against reference B and the pre-registered limits.*

1. **An independent reference, itself cross-checked.** Reference B is a PyTorch FP32 implementation written from
   the model description with exact Q4_K dequantisation. It was compared with the unmodified official Transformers
   class on *identical* weights (GGUF, FP32): top-1 100 % on all three prompts, mean |dlogit| 2.5e-6 / 1.0e-5 /
   1.9e-5, hidden states within 1.3e-6 relative per layer: float32 noise (`muse-study/transformers-reference.md`
   2(b)). llama.cpp on the CPU was rejected as a reference: its block-wise int8 activations put it 0.21 away on
   average (96.45 % top-1), which would hide any engine error smaller than that.
2. **Quantisation error separated from implementation error.** On the same implementation, measured one factor at a
   time (mean |dlogit| on the chat prompt): implementation 1e-5 < Q4_K constant 6e-4 < FP16 activations 6e-3 <
   BF16 weight rounding 0.014 < GGUF norm gains 0.018 < true BF16 compute 0.08 < llama.cpp CPU 0.21 < 4-bit K/V
   0.26 < INT8 activations 0.61. The GGUF differs from the official INT4 package mostly through norm gains stored
   as BF16 (0.018), not through the weights (6e-4). The engine is validated against the GGUF semantics.
3. **Acceptance limits registered before the runs** (`transformers-reference.md` section 3): mean <= 0.015; max
   <= 0.05 at 34 tokens and <= 0.5 at 957 and more; top-1 >= 99.5 % with flips only at near-ties. A value at the
   limit is treated as failing (section 5).

   | prompt | mean (limit 0.015) | max (limit) | top-1 | verdict |
   |---|---:|---:|---:|---|
   | short, 34 tokens | 0.00104 | 0.0053 (0.05) | 100 % | pass |
   | chat, 957 tokens | 0.00354 | 0.176 (0.5) | 99.8955 % | pass |
   | long, 2,675 tokens | 0.00583 | 0.488 at position 2,078 (0.5) | 99.9626 % | at the limit: failing |

   MEASURED, one run, `results/muse-int/slot_logs/30_int_core.sh.log`. Per-layer residuals locate a divergence:
   on the short prompt the relative RMS error of the residual stays between 1.2e-4 and 6.2e-4 in layers 0-34
   (`results/muse-tc/79c2_tc_final2.sh.log`).
4. **NaN poison and K/V check modes.** With `HOUSHO_KV_POISON` the pool and every freed page are filled with 0xff
   (float16 NaN): a kernel that reads a row nobody wrote changes the logits at once. With `HOUSHO_MUSE_KV_CHECK` a
   kernel walks the device page tables before every step and counts entries outside the pool and pages in the read
   range. Old model: 3 x 1,500 randomized operations with the host tier, 0 mismatches
   (`results/native_cuda/kv_poison/`, `vcm3-speed`).
5. **Fault injection and negative controls.** A check that cannot fail proves nothing: three deliberately broken
   variants of the ring (stale page, early free, wrong counts) must fail and do; aborted transfers, cancelled
   creators and exhausted pools are staged (24,000 randomized operations against an engine that never evicts and
   nine staged pressure cases on the old engine, `README.md` on `main`).
6. **Identity against clean uncached execution for every reuse optimisation.** Fork, copy on write, snapshot hit,
   eviction and restore, ring trim, chunked prefill, batching with other sequences, cancel / pause / resume (5 cases,
   1,900 + 400 tokens across position 2,048), state seats: each is compared bit for bit (tokens and logits hashes)
   with a run that does not use it. Tolerances are used only between kernel families with different arithmetic.
7. **Old-model regression hashes.** Every merge into the Muse branch re-runs the old model: bit identity (tokens
   hash `663b014ac1196298`, logits hash `fb06326a9d1b8416`, 159.3 tok/s) and engine identity (32 agent-turns) pass
   on the merged build (`results/muse-int/slot_logs/3q1_*`, `3q2_*`).
8. **Thermal confound.** Every cell logs temperature and SM clock before and after; cold cells wait for <= 68 C;
   sustained runs report 30-second windows; a comparison is made between runs at the same thermal state or is
   marked as confounded (the VCM3 agent counts are: 69-77 C at 64 agents, 83 C from 128 on).

## 5. Negative results and failures

| what | result | cause |
|---|---|---|
| FP16 K/V storage, long prompt | max |dlogit| 0.488 at position 2,078 against a limit of 0.5: **treated as failing** | CPU emulation reproduces it: FP16 rounding of K and V alone gives max 0.71 (K only 0.47, V only 0.21; window layers 0.58, global layers 0.11), a second equally valid FP16 grid gives 1.20, and two FP16 engines differ from each other by 1.27; with float32 K/V the GPU is at 0.014. The error sits at a few ill-conditioned positions (p99 0.14) and correlates with the final hidden error (0.92), not with entropy. Candidate storages of the same 16 bits (int16 with one scale per position and K/V head) give 0.06-0.15. **Fix proposed, not implemented, untested.** `results/muse_glimmer/diag_long2675_report*.txt` (`muse-int`) |
| `flash` attention | long-prompt max 0.689 against reference B; up to 1.0 from `fast` at one position | another summation order on top of FP16 K/V; experimental, not default (`results/muse-attn/98_attn_core_flash.sh.log`) |
| Old-model CUDA step graph (`HOUSHO_GRAPH=1`) | 256 of 256 agent-turns differ from the default configuration in the reference pattern, while the seats run with the graph equals it | **cause not identified**; pre-checks had passed. Off by default, not to be used for measurements. The 392 tok/s figure is a replay of one captured step in the profiler, not a generation speed (`results/native_cuda/vcm3_fast_run1/README.md`, `vcm3-speed`; `docs/speed-config-20261223.md`, `speed`) |
| `stall_append` (B) against stall rebuild (A), Muse, two pairs | repeated-prefill share 17.1 % and 17.5 % against a registered limit of 10 %: **rule not met in either pair; not taken forward** | budget rebuilds remain (4 per run); tok/s below A in pair 1 and above in pair 2; solved per GPU-hour not below A (`docs/muse-stall-append-protocol.md`, status 4.7) |
| Scheduler policies | no throughput gain; latency moves between TTFT and TPOT | one forward pass per step and the prompt rows in it bound the load (SIMULATED; no policy has run on the GPU) |
| 16 real agents against 8 (Muse) | 71.5 against 67.8 tok/s: no more throughput; 12 of 16 sessions hit their time limit | 61 % of the wall time was prefill, in mixed steps of 1.14 s during which every decoder waits; each agent got half the rate |
| 256 agents x 8K (synthetic) | accommodated (0 errors, 0 memory waits, 64.1 GiB process memory) but 158.7 tok/s over 2,518 s = 0.65 tok/s per agent; 210 of 256 finished in the limit; TTFT p95 1,316 s | 76 % of the step time was prompt rows: all first prompts at once, the shared prefix not yet a snapshot (section 3.13). After the prompts the decode phase ran at about 517 tok/s. With `HOUSHO_PREFIX_WAIT=1` the same load ran at 204.7 tok/s and all 256 finished (one pair, hot) |
| Sequence-id exhaustion fix, old model | two GPU runs **invalid** | run 1 started while another test held the GPU (queue ordering error); run 2 built a second engine in one process and two copies of the 62 GiB model do not fit: defects of the test, not results about the fix (`results/btf/seq_exhaust/README.txt`, `seqfix`). Re-run on Muse, where two engines fit: old allocation times out (exit 124), fixed passes (`results/muse_glimmer/seq_exhaust/`, `muse-int`) |
| Docker network pool | 5 of 32 trials failed before the agent started in both 32-agent jobs | the daemon's 31 built-in address pools, 27 free. An explicit subnet per trial works (600 networks created, isolation kept); opt-in, not merged (`docs/docker-network-scaling.md`, `net-pool`) |
| CPU oversubscription | 128 / 256 real agents are possible on this host only at 5.3 / 10.7 times the cores in declared limits | 24 cores; without oversubscription the ceiling is about 20 light trials. Such runs are load experiments, not scores under official conditions (same document; UNVERIFIED at 128 / 256) |
| Virtual context memory under pressure, old model (2026-12-20) | illegal memory access with the host tier; endless wait without it | a restore that stopped half way left a "resident" sequence with a stale page table; prompts sharing a full pool deadlocked and one context retried 105,065,424 times in 240 s. Fixed: page states, all-or-nothing restore, exact admission, memory committed before a prompt starts (`docs/vcm-memory-pressure-p0.md`, `main`) |
| VCM3 first run | 1 of 256 agent-turns failed: "no recurrent state buffer can be freed" | `defragment()` forks a sequence to another id; both share one buffer and the only eviction candidate frees nothing. Fixed (sharers outside the step are evicted first) and reproduced by a minimal test (`docs/vcm3-milestone-20261224.md`, `vcm2`) |
| Chunk-wise delta rule, old model | 0.90x-1.01x: no speed-up; logits differ within float16-state rounding | the update is not bound by state traffic (`docs/native-prefill.md`, `main`) |
| Bounding prefill steps for decode latency, old model | 16.0 tok/s in the 17-agent mixed load against 39.6: not adopted | `README.md`, `docs/mixed-load.md` (`main`) |
| Tiled attention, old model, in the mixed load | 43.0 -> 39.6 tok/s: no measurable effect although the bench gained 1.43x | the load was bound by rebuilds after compaction (`docs/attention-kernels.md`, `main`) |
| Tensor-Core tilings with more warps | 18 / 20 warps and two barriers: no gain; 21 warps refused by the launch | `results/muse-tc/79d_tc_probe4.sh.log` |
| First 8-agent Muse attempt | reached a foreign program on port 8189 (the probe accepted HTTP 404) | fixed (`curl -f`); the run was repeated |
| Old-model rotation with a 16-token quantum at 64 x 65,536 | 43 % of the throughput without rotation | not explained by transfer time; prefill per generated token tripled (`docs/scaling-next-steps.md`, `main`) |

### 5.1 Decision: no CUDA graph for the Muse step

Source: `results/muse-int/graph/README.md` (`muse-int`; logs `results/muse-int/slot_logs/3zzb1_int_graph_probe.sh.log`,
`3zzb2a_int_graph_probe_stream.sh.log`, `3zzb2b_int_graph_probe_pass3.sh.log`). All MEASURED, one run, tool
`muse_grid` with `HOUSHO_MUSE_STEP_STATS`, cool GPU (54-70 C, 1,410 MHz), 31 steps per decode cell.

The rule was registered before the measurement: build the graph if it gains >= ~5 % at real batch sizes or is
dominant at 1-8 rows. A decode step is **1,099 kernel launches and 3 memcpys** (a prefill chunk: 1,087 and 4) with
no synchronisation inside the step and one readback at its end. The host spends 6.5-7.8 % of a decode step in
those launches, but they overlap the GPU's work, so that is not what a graph saves. The saving was bounded by
replaying one whole step as a single graph and timing launch to done:

| cell | direct step, ms | host time of the launches, ms (% of step) | the step as one graph, ms | most a graph could gain, ms (% of step) |
|---|---:|---:|---:|---:|
| decode 1 row, context 2K | 23.65 | 1.55-1.61 (6.5-6.8) | 22.48 | 1.17 (4.9) |
| decode 1 row, 8K | 26.50 | 1.77-1.91 (6.7-7.2) | 25.29 | 1.21 (4.6) |
| decode 8 rows, 2K | 26.90 | 1.76-1.89 (6.6-7.0) | 25.72 | 1.18 (4.4) |
| decode 8 rows, 8K | 30.79 | 2.06-2.42 (6.7-7.8) | 29.56 | 1.23 (4.0) |
| decode 32 rows, 2K | 54.9 | 3.64-3.69 (6.6-6.7) | 53.74 | 1.2 (2.1) |
| decode 32 rows, 8K | 63.9 | 4.34-4.39 (6.8-6.9) | 62.71 | 1.2 (1.9) |
| decode 128 rows, 2K | 114.3 | 7.60-7.68 (6.6-6.7) | 113.51 | 0.8 (0.7) |
| decode 128 rows, 8K | 138.1 | 9.40-9.55 (6.8-6.9) | 137.40 | 0.7 (0.5) |
| prefill chunk 1,024 rows at 2K-8K | 824-830 | 40.4-40.7 (4.9) | 828-833 | 0 |
| prefill chunk 1,024 rows at 8K-10K | 975 | 39.5-40.5 (4.0-4.1) | 976 | 0 |

![Figure 14](figures/engine-opt/fig14_graph_decision.png)

*Figure 14: the upper bound of the gain against the registered threshold.*

**Not built.** The bound is below 5 % in every cell: at most 4.9 % at one row on a 2K context, about 1.2 ms per
step whatever the row count, and nothing for a prefill chunk - while prefill inside the scheduler is the measured
bottleneck (section 6). The bound is generous: it still contains the end-of-step readback, which a graph does not
remove, and it leaves out the 0.5 ms a new instantiation costs (capture 0.35-0.4 ms, launch 0.08 ms) whenever the
row count, the grid dimensions or the kernel variant change, which in agent load is nearly every step. In the
real-load replay the step time minus the sum of the kernel times is 1.25-1.8 ms per step: 3.0-3.5 % of a 2-8-row
decode step, 0.2 % of a prefill chunk. Recorded for whoever revisits it: the Muse engine launches on the default
stream (capture needs `HOUSHO_STREAM=1`), the first step allocates the attention score workspace inside the step,
and several by-value arguments depend on the step. The wave pattern on which the old model's `HOUSHO_GRAPH` failed
identity (table above) was not examined.

### 5.2 Measured, nothing built

* **Prefix precomputation at server start: not built.** It would remove only the first agent's evaluation of the
  system prompt: 2.1 s of TTFT for the 3,160-token harness prompt, once (MEASURED, hot, one run: `grid.csv`, row
  `harness`, n = 1); every later agent is already served from the snapshot, or by the single flight when they
  start together. The decision is recorded here; the files on `muse-int` hold the measurement, not the decision.
* **Prompt-layout change (prefix-aware harness): not built.** The rendered first prompt already puts the fixed text
  first and ends the common prefix where the task text begins. For rebuilt prompts, over 6 runs and 69 rebuilds
  (679,554 rows evaluated again) 10 of the 30 later rebuilds reused the stable part: 15,341 rows = 2.3 % of the
  rebuilt rows, 0.6 % of all prompt rows (MEASURED). At a 100 % hit rate it would be 46K rows = **1.8 % of prompt
  rows** (ARITHMETIC by log replay; the census marks it LOG), below the registered 2 % threshold
  (`docs/muse-duplication-census.md` section 6, `muse-int`).

## 6. Current bottleneck and open work

From `docs/muse-glimmer-status.md` section 5 (`muse-int`). Everything in this section is a plan or a hypothesis
unless marked MEASURED.

* **Bottleneck (MEASURED):** prefill inside the scheduler. With real agents 50-61 % of the wall time at budget
  12,000 and 31-38 % at 48,000 is prompt rows, evaluated at 520-700 rows/s hot, and every decoder waits behind
  them. The fitted cost is 1.06-1.21 ms per prompt row hot against 1.0 ms per row on the cool bench at 8K.
* **HYPOTHESIS:** the scheduler's prefill rate is the bench rate at the hot clock and at deeper contexts; chunking
  and mixing with decode rows delay the decoders but do not explain the rate. To be tested by step-budget replays.
* **Shared prefix:** `HOUSHO_PREFIX_WAIT` has passed its GPU cases and the grid and has run 256 x 8K (section
  3.13); it is still default-off. Open: the default, uncached counterparts of the large cells (not made), and a
  scope field in the snapshot key before any multi-tenant use (census section 5).
* **Cooperative workload (section 3.14):** every cell is one run on a hot GPU with the arms not thermally matched.
  Open: repeated measurements (at least 3 per cell, arm order rotated; queued, not yet in the registered protocol);
  the independent arm at 8K x 64, 16K x 8 / 32 and 32K x 8 (scripts queued) and at the larger 16K / 32K cells (not
  planned, for GPU time: no ratio will exist there); automatic sharing in the remaining 7 of its 12 cells and at
  longer private contexts; per-assignment completion times (p50 / p95: the driver does not record them); the
  27 % higher wall of automatic sharing at 2K x 64 (unexplained, one run); an assignment hard enough for success
  to differ between arms; the combination with shared-prefix attention (branch `muse-spa`, when it delivers a
  validated kernel). **HYPOTHESIS:** in real cooperative agent work, with tools and many turns, the gain is
  bounded by the share of the common material in all prompt rows, as the private-context series indicates; no
  run has tested it.
* **K/V precision:** a storage with the same 16 bits per element for the long-prompt maximum (proposed; section 5).
* **Attention workspace:** equality of the workspace and streaming kernels at large sizes, then `auto` by default.
* **Capacity (ARITHMETIC, not measured):** an 8K agent with the ring and a shared 2,415-token prefix needs 162 MB;
  512 agents = 83 GB (GPU pool 62 + host 21) fits; 1,024 agents = 166 GB does not fit 125 GB of RAM at 8K, and would
  at contexts <= about 6.9K or with a longer shared prefix.
* **Queued or not started:** 16 agents at budget 48,000; scheduler policy replays on the GPU; 512 x 8K with the host
  tier; `flash` attention validation; reasoning-strength comparison; 24-26 real agents; merging `net-pool`.
* **Completed after the status document was written** (logs on `muse-int`, commit `97cefb8`): validation on the ring
  default (byte-identical to ring off), old-model engine identity on the merged build, and the budget-32,000 run
  (section 3.17). The status document still lists them as queued.
* **Thermal:** the card spends sustained runs at 83-85 C; cold numbers are ceilings of the kernels, hot numbers are
  what a long run gets. No change to limits is planned.

## 7. Reproducing the figures

    python3 scripts/plot_engine_opt.py      # CPU only; writes docs/figures/engine-opt/*.png

The script holds the plotted numbers in small tables with the source file of each beside it. Figures 1, 2 and the
right half of Figure 6 are schematics and say so; no plotted point is simulated or interpolated. Figures 10-13
plot `results/muse-int/singleflight/grid.csv` and Figure 14 the table of `results/muse-int/graph/README.md` (both
on `muse-int`); where the uncached run of a cell was not made, nothing is drawn for it. Figures 15-18 plot
`results/coop/summary.csv` (`muse-int`, commit `932f90c`), copied into the table `COOP` of the script: the
cooperative workload of section 3.14, never drawn together with Terminal-Bench runs; where the independent arm
of a cell was not run, nothing is drawn or estimated for it.
