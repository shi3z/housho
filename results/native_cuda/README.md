# Native CUDA kernels: measurements (A100 80GB, cold GPU, 60-67 C)

Kernel micro-benchmarks of the from-scratch engine. No model throughput is claimed here:
these are single operations on one real tensor (`blk.0.ffn_up_exps.weight`, 512 experts of
640 x 2560, IQ3_S in the file, N4 layout on the GPU).

## One expert matrix, B tokens (`n4_single_matrix.txt`)

`fused_v0` decodes N4 inside the kernel (float32, one block per output row). The cuBLAS
columns use weights decoded beforehand to float32 or float16, which the full model cannot
afford: its 4-bit weights expanded to float16 would not fit in 80 GB. They show what a
well-tuned dense product costs, as a target for fused kernels.

* `fused_v0` is correct (relative error 5e-7 against float64 on the CPU) and 10 to 160
  times slower than cuBLAS: 70 us at B=1, 1.95 ms at B=128, against about 10 us for the
  float16 Tensor Core product at every B up to 128.
* float16 weights and inputs with float32 accumulation differ from float64 by 2-3e-4
  relative on this matrix.

## All experts of a layer in one launch (`n4_grouped_v1_v2.txt`)

T tokens x 10 experts each, grouped by expert, one launch for all pairs; routing is
uniform random here (the real distribution is still to be measured).

* `grouped_v1`: float32, one thread per output row, up to 4 tokens of an expert per block.
* `grouped_v2`: Tensor Cores (`mma.sync` m16n8k16, float32 accumulation), up to 8 tokens of
  an expert per block. The weight operand is the integer table value, which float16 holds
  exactly; the float32 scale of each group of 32 columns multiplies the float32 partial
  sum. Weights are therefore not rounded; the error against float64 (2-3e-4 relative) is
  that of rounding the activations to float16.

| tokens | pairs | distinct experts | v1 float32, ms | v2 Tensor Core, ms | v2 us per pair | v2 max rel. error |
|---|---|---|---|---|---|---|
| 1 | 10 | 10 | 0.22 | 0.07 | 6.87 | 2.49e-04 |
| 2 | 20 | 20 | 0.23 | 0.07 | 3.61 | 2.44e-04 |
| 4 | 40 | 38 | 0.35 | 0.14 | 3.50 | 2.55e-04 |
| 8 | 80 | 76 | 0.62 | 0.27 | 3.39 | 2.31e-04 |
| 16 | 160 | 140 | 0.88 | 0.47 | 2.92 | 2.10e-04 |
| 32 | 320 | 246 | 1.57 | 0.79 | 2.47 | 3.09e-04 |
| 64 | 640 | 359 | 2.37 | 1.12 | 1.74 | 3.05e-04 |
| 128 | 1280 | 484 | 3.86 | 1.51 | 1.18 | 2.36e-04 |

Reading of these numbers: the model applies three expert matrices in each of 48 layers
(this benchmark covers one of the two shapes; the down projection is 2560 x 640). If all
three cost what this one does, `grouped_v2` spends about 0.16 s per decode step on expert
products at 64 tokens and 0.22 s at 128, which by itself caps throughput near 400 and 590
tok/s. That is an extrapolation from one kernel, not a measurement of the model, and it
says the kernel is not yet fast enough for the 800 and 1000 targets: it reads weights at
about 330 GB/s, well below the card's memory bandwidth. Not yet profiled with Nsight.

## Tiled layout and no per-block staging (`n4_grouped_v4.txt`, GPU 42-45 C)

Two changes to `grouped_v2`, same arithmetic, same error:

* `grouped_v3`: weights re-laid in tiles of 16 rows x 32 columns (256 code bytes row-major
  followed by the 16 float32 scales, 320 contiguous bytes; a lossless permutation of N4).
  The k slots of the two `mma` instructions are permuted so that a lane's four code bytes
  are one 32-bit word, and one warp step is one contiguous 320-byte read instead of 16
  separate row streams. On its own this helped little (1.12 -> 0.86 ms at 64 tokens),
  because each block still staged up to 8 activation vectors in 42 KiB of shared memory,
  which allows only 3 blocks per SM.
* `grouped_v4`: activations are read from one float16 copy in global memory, written once
  per step. Shared memory per block is 1 KiB (the code-byte lookup table).

| tokens | pairs | distinct experts | v2 ms | v4 ms | v4 us per pair | v4 weights read, GB/s | v4 max rel. error |
|---|---|---|---|---|---|---|---|
| 1 | 10 | 10 | 0.069 | 0.021 | 2.08 | 493 | 2.49e-04 |
| 8 | 80 | 76 | 0.272 | 0.077 | 0.97 | 1005 | 2.31e-04 |
| 16 | 160 | 140 | 0.468 | 0.144 | 0.90 | 997 | 2.10e-04 |
| 32 | 320 | 246 | 0.791 | 0.229 | 0.72 | 1098 | 3.09e-04 |
| 64 | 640 | 359 | 1.118 | 0.334 | 0.52 | 1101 | 3.05e-04 |
| 128 | 1280 | 484 | 1.512 | 0.471 | 0.37 | 1054 | 2.36e-04 |

The gate matrix gives the same times. The down projection (2560 x 640, IQ4_NL) takes
0.322 ms at 64 tokens and 0.444 ms at 128. Block shape (1 to 8 warps, 1 to 8 row tiles per
block) changes the 64-token time by about 10%; one block per group (40 tiles) is slower.

Reading:

* From 8 tokens up the kernel reads weights at 1.0-1.2 TB/s, so it is now limited by
  memory traffic rather than by arithmetic. Further gains have to come from reading fewer
  bytes: a denser layout, or fewer distinct experts per step than uniform routing gives.
* Extrapolation, not a measurement of the model: three expert matrices in 48 layers at
  these times are about 47 ms per decode step at 64 tokens and 66 ms at 128, i.e. the
  expert products alone would allow roughly 1350 and 1940 tok/s. Everything else in a
  step (routers, delta-net, attention, mixers, output projection, scheduling) is not
  included and not yet implemented on the GPU.
* This layout does not fit the card as it stands. With float32 scales it is 5.0 bits per
  weight: the IQ3_S up/gate experts grow from 31.6 to 45.9 GiB and the IQ4_NL down experts
  from 18.9 to 21.0 GiB, which with the remaining 9.7 GiB of weights is 76.6 GiB before
  any KV, state or workspace (the 26.8 GiB per-layer embedding table is not counted and
  has to stay in host memory in any case). Lossless denser forms to be implemented:
  float16 scales for IQ4_NL (its scales are float16 in the file; 4.5 bpw, same size as
  the file), and for IQ3_S one float16 per 256 columns plus a one-byte odd multiplier per
  32 columns (4.31 bpw, 39.6 GiB), or decoding the 3.44 bpw grid directly in the kernel.

## Q8_0 dense product (`q8_dense_v1.txt`)

`src/native/cuda/dense.cu`, used for the delta-net and attention projections, the mixers
and the shared expert. Tiles of 16 rows x 32 columns (512 int8 codes + the 16 float16 block
scales of the file: 8.5 bits per weight, same size as the file, lossless). The int8 code
is exact in float16; the scale multiplies the float32 partial sum of each 32-column block.
Up to 32 tokens share one read of the weights; the 8 warps of a block split the columns of
one row tile and their partial sums are added in fixed order.

| matrix | rows x cols | 1 token, ms | 64 tokens, ms | 128 tokens, ms | error vs float64, same float16 input | vs float32 input |
|---|---|---|---|---|---|---|
| attn_qkv | 10240 x 2560 | 0.036 | 0.145 | 0.286 | 1.3e-7 | 2.8e-4 |
| attn_gate | 6144 x 2560 | 0.025 | 0.107 | 0.178 | 1.2e-7 | 2.7e-4 |
| ssm_out | 2560 x 6144 | 0.026 | 0.083 | 0.162 | 1.3e-7 | 2.5e-4 |
| ffn_up_shexp | 640 x 2560 | 0.011 | 0.017 | 0.027 | 1.0e-7 | 1.9e-4 |
| hc_ffn_down | 320 x 10240 | 0.030 | 0.052 | 0.053 | 1.9e-7 | 3.0e-4 |

The kernel's own error is 1e-7; the 2-3e-4 is the rounding of the activations to float16.
Results are bitwise independent of the batch (about 1,250 token results per matrix compared
with the token computed alone). At 64-128 tokens the large matrices run at about 7% of the
card's Tensor Core peak: the per-lane table lookups and activation loads dominate, not the
arithmetic. Not optimized further yet.

## Whole expert block of a layer

See `../moe_routing/README.md` (`moe_block_layer0.txt`): router, top-k, grouping, three
expert products and the weighted sum on the GPU, checked against the CPU reference on real
activations, with the measured routing distribution.

## Compact lossless expert layouts (now used by the expert block)

The 5.0 bits-per-weight tile above does not fit the card for the whole model, so the
engine stores the scales in the factored form of the file instead of as float32:

| file encoding | GPU layout | bits per weight | file | all such expert weights |
|---|---|---|---|---|
| IQ4_NL (down) | tile = 256 code bytes + 16 float16 scales | 4.5 | 4.5 | 18.9 GiB (same as the file) |
| IQ3_S (up, gate) | 8 tiles of (256 code bytes + 16 int8 multipliers) + 16 float16 block scales | 4.3125 | 3.4375 | 39.6 GiB (file 31.6) |
| IQ4_XS (up, gate of some layers) | same as IQ3_S | 4.3125 | 4.25 | 0.84 GiB (file 0.83) |

The kernel forms float16 scale x integer multiplier in float32, the same product the
decoder of the format forms, so the result is unchanged: the expert block gives the same
errors against the CPU reference (max 4.06e-4, mean 1.41e-4) and the same times as with
float32 scales. Layer 0 takes 1.287 GiB instead of 1.470 GiB. The remaining 8 GiB over the
file size is the price of 4-bit codes for IQ3_S; decoding its 3.44-bit grid inside the
kernel would remove it and is not implemented.

## A whole recurrent layer on the GPU (`rec_layer_check.txt`)

`src/native/cuda/layer.cu`: hyper-connection mixers, gated delta-net with its recurrent
state held on the GPU per sequence slot, expert block, shared expert, residual update.
`tests/native_cuda_layer_check` feeds the layer the reference residual of the layer below
at each of 96 positions of the code text (token embedding for layer 0) and lets the layer
keep its own state, so both the arithmetic and the drift of the state are compared with
the native CPU reference. The error is max |GPU - reference| over the residual, relative
to the largest change the layer makes to it.

| layer | mean error | max error where the expert set matches | expert sets equal to the reference | batched copies bitwise equal to the solo run |
|---|---|---|---|---|
| 0 | 7.0e-4 | 1.0e-3 | 95/96 | 480/480 |
| 5 | 3.4e-4 | 1.4e-3 | 96/96 | 480/480 |
| 6 | 2.4e-4 | 6.3e-4 | 96/96 | 480/480 |

* The one differing position (layer 0, position 27, error 3.7e-2) is an expert flip caused
  by the float16 activations upstream of the router, the effect measured in
  `docs/precision-sensitivity.md`. It is a property of the precision plan, not a defect of
  the kernels; whether it matters is a question for output-level evaluation.
* No growth of the error over the 96 positions is visible (position 95 of layer 0: 5.5e-4).
* Batch invariance with state: five copies of the sequence in different state slots,
  started 0/1/3/7/20 steps apart and batched together in an order different from the slot
  order, give bitwise the same residuals and expert selections as the sequence alone.

Time of one layer (about 35 kernel launches, not fused, no CUDA graph):

| tokens | ms per layer |
|---|---|
| 1 | 0.68 |
| 8 | 0.84 |
| 32 | 1.37 |
| 64 | 2.05-2.19 |
| 128 | 3.38-3.54 |

This is one layer type measured in isolation. The attention layers, the per-layer
embedding, the output projection and a driver for the whole model do not exist on the GPU
yet, so no model throughput can be stated. For orientation only: 48 layers at this cost
would be 0.10 s per step at 64 tokens and 0.16 s at 128, with most of the time in many
short latency-bound kernels that have not been fused or tuned.

## A whole attention layer on the GPU, with paged K/V and fork (`attn_layer_check.txt`)

`src/native/cuda/kv.cu`: K/V rows and indexer keys of all 12 attention layers in
ref-counted physical pages of 64 positions (float16, 27.0 KiB per position, 1.69 MiB per
page), one page table per sequence slot on the device. A fork copies the page table only;
appending into a shared, partly filled page copies that page first (copy on write), with
the copy and the page-table update enqueued on the stream ahead of any kernel that could
read them. `layer.cu`: query/key projections, norms, rotation, scores, softmax and value
sum in float32 over float16 rows, output gate, output projection, then the same expert
part as the recurrent layer. Same test as above on the code text (96 positions, all of
them attended; block selection beyond 2,051 positions is not exercised here):

| layer | mean error | max error | expert sets equal | batched copies bitwise equal | fork: child and parent bitwise equal to the unforked run |
|---|---|---|---|---|---|
| 3 | 3.3e-4 | 9.9e-4 | 96/96 | 480/480 | 118/118 |
| 7 | 3.4e-4 | 6.8e-4 | 96/96 | 480/480 | 118/118 |

Fork test: a sequence is forked at position 37 (inside a page) into two children. One
child and, afterwards, the parent continue with the text and must reproduce the unforked
run bit for bit; the other child is fed different inputs at the same positions (all 59 of
its results differ, as they should) and must not disturb them. Two copies on write
happen (one per child; the parent is the last owner and copies nothing); a nested fork of
a child keeps its two pages alive after its ancestors are released, and the pool returns
to zero pages at the end. (The CPU reference of this dump kept K/V in float32; the GPU
stores float16, which is part of the error shown.)

Time of one attention layer with 96 positions of context per sequence: 0.85 ms at 1
token, 1.86 ms at 64, 2.89 ms at 128. Long contexts are not timed yet.

## The remaining layer variants (`other_layers_check.txt`)

Same test, same text. Layer 1 has the per-layer embedding (`ple_forward`: the 26.8 GiB
hash table stays in host memory, the host gathers 16 rows per token and uploads 2,560
values; projections, gate, dilated convolution and its per-sequence history are on the
GPU). Layers 2 and 4 store the down projection of the experts as Q8_0, layer 2 also has
IQ4_XS up/gate experts.

| layer | variant | mean error | max error where the expert set matches | expert sets equal | batched copies bitwise equal |
|---|---|---|---|---|---|
| 1 | recurrent + per-layer embedding | 1.2e-4 | 4.6e-4 | 95/96 | 480/480 |
| 2 | recurrent, IQ4_XS and Q8_0 experts | 3.5e-4 | 4.2e-4 | 95/96 | 480/480 |
| 4 | recurrent, Q8_0 down experts | 2.5e-4 | 5.9e-4 | 96/96 | 480/480 |

With layers 0, 3, 5, 6 and 7 above, every layer type and every weight encoding of the
checkpoint's layers has been run on the GPU against the CPU reference, each layer on its
own with reference inputs. The layers have not yet been chained into a whole-model
forward on the GPU (token embedding, output mixer and Q6_K output projection are missing).

## Long context and block selection (`attn_layer_long_check.txt`), whole model (`model/`)

Attention layers 3 and 7 on 2,300 positions of source code (reference with float16 K/V
rows, as on the GPU): mean error 5.3e-4 / 4.3e-4, expert sets equal at 2,292 / 2,299 of
2,300 positions. Beyond 2,051 positions the GPU selects blocks itself (indexer scores,
threshold by bisection, compaction in block order): the attended list is identical to the
reference at 247/249 and 246/249 positions, 99.998% of attended positions in common. Batch
invariance (11,500 results) and fork at position 2,100 (400 results) are bitwise exact.
One attention layer with 2,300 positions of context: 2.77 ms at 1 token, 6.3 ms at 64,
11.1 ms at 128.

Whole-model results (GPU vs CPU reference on three texts, cold and sustained throughput,
VRAM) are in `docs/native-cuda-engine.md`; raw output and GPU telemetry in `model/`.

## Memory layout, state, prefill, agents (2026-12-19/20)

Described in [docs/native-memory-and-agents.md](../../docs/native-memory-and-agents.md).

| files | what |
|---|---|
| `moe_block_iq3s_direct.txt`, `moe_block_iq3s_expanded.txt` | IQ3_S read as stored (3.4375 bpw) against the 4-bit expansion: bitwise equal outputs, sizes, kernel times |
| `v2/check_code.txt` | whole model with the new defaults against the CPU reference |
| `state/study_*.txt`, `state/control_*.txt` | stored-state precision: float16, bfloat16, int8, a one-bit control; 6,144 / 4,096 tokens of code, English, Japanese |
| `state/fork_test_f16_shared.txt`, `state/fork_latency.txt` | fork with shared state snapshots: bitwise test, latency and bytes copied |
| `ple/row_reuse.txt`, `ple/emb_compare.txt` | per-layer-embedding rows: reuse statistics, three upload modes |
| `attn/layer3_long_serial.txt`, `attn/layer3_long_chunked.txt`, `attn/nsys_kernels_*.csv` | attention layer at 2,300 positions before and after the chunked value sum, Nsight kernel summaries |
| `prefill/prefill_test.txt` | prompt evaluation in runs of 7 to 1,024 tokens, bitwise comparison with single steps |
| `agents/bench_resident_*.txt`, `agents/sustained128.txt`, `agents/sustained128_gpu.log` | 64-256 logical agents with tool waits; 6-minute run with temperature log |
| `agents/bench_roundrobin_v1.txt`, `agents/bench_lru.txt`, `agents/superseded/` | failed scheduling variants (thrashing, unnecessary evictions), kept |
| `quality/probe_*.txt`, `quality/probe_*.tsv` | retrieval and multi-hop questions with float32 and float16 state, two seeds |
| `agent_runtime/` | the runtime's own tests (`test_correctness`, `test_agent`) on the native engine |
| `sched/` | `bench_scaling` on the native engine: time to first token, inter-token latency, prefill and decode rates |
| `tokenizer/check.txt` | native tokenizer against the reference tokenizer |
