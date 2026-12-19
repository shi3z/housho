# HOUSHO native CUDA engine: status and measurements

Everything in this document was measured with the from-scratch engine in `src/native`
(no llama.cpp or GGML code in the library; see "Dependencies"). Results of the old
llama.cpp-based backend are in `docs/PERFORMANCE.md` and `results/swe_history/` and are
not comparable line by line: different engine, different numerics, different test conditions.

Model: Qwen3.8 Flash Next (48 layers: 36 gated delta-net, 12 block-sparse attention; 512
experts per layer, 10 used per token; checkpoint 87.2 GiB in mixed 3-8 bit encodings).
GPU: one NVIDIA A100 80GB PCIe (SM80). Date: 2026-12-19.

## What exists

| part | file | state |
|---|---|---|
| GGUF reader, decoders for all encodings of the checkpoint | `src/native/gguf.cpp` | bit-identical to the `gguf` Python package on real tensors |
| CPU reference of the whole model (float32, float64 accumulation) | `src/native/qwen38_ref.cpp` | the numerical reference of the GPU engine |
| Expert block: router, top-k, cross-agent grouping, expert products, weighted sum | `src/native/cuda/moe.cu` | on GPU, checked |
| Dense products with Q8_0 and Q6_K weights | `src/native/cuda/dense.cu` | on GPU, checked |
| Recurrent layer, attention layer, per-layer embedding, mixers | `src/native/cuda/layer.cu` | on GPU, checked |
| Paged K/V with page tables, fork, copy on write | `src/native/cuda/kv.cu` | on GPU, checked |
| Whole model: embedding, 48 layers, head, output projection, greedy choice | `src/native/cuda/model.cu` | on GPU, checked against the CPU reference |
| Tokenizer, sampling other than greedy, prefill of several tokens of one sequence per step, agent runtime on this engine | | not done |

## Precision plan

Chosen from the per-operand study in [precision-sensitivity.md](precision-sensitivity.md):

* Weights are never rounded. Every quantized encoding is re-laid losslessly into tiles of
  16 rows x 32 columns of integer codes plus scales. The integer code (4-bit table value or
  int8) is exact in float16; the scale multiplies the float32 partial sum of its block.
* Activations entering a product with quantized weights are rounded to float16; the
  products run on Tensor Cores (`mma.sync` m16n8k16) with float32 accumulation.
* Router, alpha/beta, injection and shared-expert gate (float32 weights), all norms, the
  softmaxes and the delta-net state are float32, long sums in float64.
* Attention K/V rows and indexer keys are stored as float16 and used in float32.
* Every per-token result is computed by a code path that does not depend on the rest of the
  batch (fixed summation orders, one accumulator per token).

## Correctness

### Whole model, free running, against the CPU reference (`results/native_cuda/model/check_*.txt`)

The same 96 tokens through both engines; nothing is teacher-forced, so every difference
propagates through recurrent state and K/V rows.

| text | top-1 token equal | mean KL(cpu ‖ gpu), nats | perplexity cpu | perplexity gpu | ratio |
|---|---|---|---|---|---|
| source code | 96/96 | 1.5e-3 | 2.0607 | 2.0568 | 0.998 |
| English | 93/96 | 8.1e-3 | 8.5841 | 8.5926 | 1.001 |
| Japanese | 93/96 | 3.5e-3 | 28.8541 | 28.7292 | 0.996 |

At the first positions the logits agree to about 0.005 (KL 1e-7). The difference grows to
KL 1e-3..1e-2 once the first MoE expert sets differ, the effect described in the precision
study; perplexity changes by 0.1-0.4% in either direction. 96 tokens per text is a small
sample: it shows the engines implement the same model, not that quality is unaffected on
long generations or on tasks. No task-level evaluation (code generation, agent benchmark)
has been run on the native engine yet.

### Layer by layer with reference inputs (`results/native_cuda/*_check.txt`)

Each layer gets the reference residual of the layer below at every position and keeps its
own state on the GPU. Error = max |GPU - reference| relative to the largest change the layer
makes to the residual.

| layer | type | positions | mean error | max error with matching expert set | expert sets equal |
|---|---|---|---|---|---|
| 0 | delta-net | 96 | 7.0e-4 | 1.0e-3 | 95/96 |
| 1 | delta-net + per-layer embedding | 96 | 1.2e-4 | 4.6e-4 | 95/96 |
| 2 | delta-net, IQ4_XS + Q8_0 experts | 96 | 3.5e-4 | 4.2e-4 | 95/96 |
| 3 | attention | 2,300 | 5.3e-4 | 1.8e-3 | 2,292/2,300 |
| 4 | delta-net, Q8_0 down experts | 96 | 2.5e-4 | 5.9e-4 | 96/96 |
| 5, 6 | delta-net | 96 | 3.4e-4, 2.4e-4 | 1.4e-3, 6.3e-4 | 96/96 |
| 7 | attention | 2,300 | 4.3e-4 | 2.0e-3 | 2,299/2,300 |

Block selection (contexts beyond 2,051 positions, 249 positions tested per layer): the
attended list is identical to the reference at 247/249 (layer 3) and 246/249 (layer 7)
positions; where it differs, one block of 4 positions among 2,048 is exchanged (nearly
equal indexer scores).

### Invariance (bitwise)

| test | result |
|---|---|
| expert block: 2,394 token results in 40 random batches (1-128 tokens, random order, repeats) vs the token alone | 0 differ |
| dense kernels: about 1,250 token results per matrix in random batches vs alone | 0 differ |
| each of layers 0-7: 5 copies of a sequence in different slots, started 0/1/3/7/20 steps apart, batched in another order (480 results per layer; 11,500 for the 2,300-position runs) | 0 differ |
| attention layers: fork inside a page into two children; one child and the parent continue the text, the other child diverges (118 results at 96 positions, 400 at 2,300) | 0 differ from the unforked run |
| whole model (`model/fork_test.txt`): fork at position 85 into two children, nested fork of a child at 122, parent continues after its children; 189 logit vectors of 248,320 values | 0 differ from the unforked run (the diverging child differs at 75/75 steps; 3 copies on write; pool returns to 0 pages) |
| whole model: a sequence re-run in a slot after release | bitwise equal |
| router logits vs CPU reference, 477 positions | bitwise equal |

Not yet tested: pause/resume to host memory, whole-model batches where sequences join and
leave in the middle of a run (tested per layer only), contexts beyond 2,300 positions
against the reference.

## Context memory and fork

* Attention K/V rows and indexer keys of all 12 attention layers live in ref-counted
  physical pages of 64 positions (1.69 MiB per page, 27.0 KiB per position). Each sequence
  slot has a page table on the device; kernels address rows as (slot, position).
* Fork copies the page table and adds references. Appending into a shared, partly filled
  page first copies that page (copy on write). Copies and page-table updates are enqueued
  on the same stream as the kernels, ahead of any kernel that could read them.
* Delta-net state (3.1 MiB per layer and sequence, 110 MiB per sequence) and the
  per-layer-embedding history are recurrent state: held by value per slot, copied by a
  fork, never shared.
* Tiers below the GPU (host RAM, NVMe) and Engramer prefetch are not implemented in the
  native engine. The one host-memory tier in use is the 26.8 GiB per-layer embedding
  table, which stays in the mapped file; the host gathers 16 rows per token.

## Throughput (whole model, greedy decoding, `results/native_cuda/model/bench_*.txt`)

![Throughput](figures/native_cuda_throughput.png)

Cold burst, 256 generated tokens per sequence after a 32-token prompt (contexts up to 288
positions), GPU 38-63 C, no throttling:

| sequences | tokens/s, all sequences | ms per step |
|---|---|---|
| 1 | 27.4 | 36.5 |
| 2 | 53.5 | 37.4 |
| 4 | 99.7 | 40.1 |
| 8 | 173.9 | 46.0 |
| 16 | 294.6 | 54.3 |
| 32 | 426.0 | 75.1 |
| 64 | 608.6 | 105.2 |

Sustained, 32 sequences x 4,096 generated tokens (7.9 minutes, 131,072 tokens):
**277.0 tokens/s** over the whole run. 446 tok/s over the first 128 steps, 337 around step
1,000, 259 at step 2,048, then 235-245 to the end. Two things happen during the run and
are not separated by this measurement: the attended context grows (to the 2,048-position
cap, reached at step 2,019), and the GPU reached 84 C after about 160 s of decoding and
reported thermal throttling for the rest of the run (63 of 130 samples, power down from
about 250 W to about 185 W).

Reading against the targets (400 / 800 / 1,000 tok/s aggregate):

* 400 tok/s is exceeded in cold bursts at 32 and 64 sequences with short contexts. It is
  **not** met in the sustained run (277 tok/s), and no claim of 400 sustained is made.
* 800 and 1,000 are not met in any measurement.
* 64 sequences with long contexts were not measured: they do not fit (see VRAM).
* 128 sequences do not fit at all with the current layouts.

Where the time goes (single-layer measurements in `results/native_cuda/README.md`): a
recurrent layer takes 0.68 ms at 1 token and 2.1 ms at 64; an attention layer with 2,300
positions of context takes 2.8 ms at 1 token and 6.3 ms at 64. A step is about 1,700
kernel launches, most of them short and latency-bound; nothing is fused, no CUDA graph is
used, and the attention value sum runs a serial loop over the attended positions. The
expert products themselves read weights at about 1.1 TB/s, i.e. at memory bandwidth, and
real routing touches 205 distinct experts per layer at 64 tokens instead of the 367 of
uniform routing (`results/moe_routing/README.md`). Nsight profiles have not been taken yet.

## VRAM (GiB, allocated by the engine; `nvidia-smi` peak in the last column)

| | 1 slot, 160 positions | 64 slots, 352 positions | 32 slots, 4,192 positions |
|---|---|---|---|
| expert matrices (lossless 4.31 / 4.5 / 8.5 bit layouts) | 63.477 | 63.477 | 63.477 |
| other layer weights | 3.665 | 3.665 | 3.665 |
| output projection and head mixer | 0.747 | 0.747 | 0.747 |
| router (float32) | 0.234 | 0.234 | 0.234 |
| delta-net state | 0.110 | 7.014 | 3.507 |
| per-layer-embedding history | 0.000 | 0.022 | 0.011 |
| K/V and indexer pages, page tables | 0.031 | 0.659 | 3.507 |
| compute workspace | 0.008 | 0.128 | 0.067 |
| total allocated by the engine | 68.272 | 75.945 | 75.215 |
| device memory in use (`nvidia-smi`, includes the CUDA context) | 69.5 | 77.2 | 76.4 |

Not on the GPU: the per-layer embedding table (26.8 GiB, host memory). Engramer: not
used by the native engine.

The card is nearly full. Weights take 68.1 GiB, of which 8 GiB is the price of storing
the IQ3_S experts as 4-bit codes (4.31 bits per weight instead of 3.44). Each sequence
needs 110 MiB of delta-net state plus 27 KiB per position. With 64 sequences about 1.3 GiB
is left for positions, i.e. about 700 positions per sequence unless pages are shared by
forks. Options, none implemented: decode the IQ3_S grid in the kernel (-8 GiB), float16
delta-net state (-50% of state; measured in the precision study as changing 6-17% of
expert sets with no visible perplexity change at 96 tokens), host-memory tier for cold pages.

## Dependencies

`libhousho_native.a` and `libhousho_native_cuda.a` contain no llama.cpp or GGML symbol
(`nm` shows none) and the GPU binaries link only the CUDA runtime (libcudart), libstdc++, libgomp, libm and
libc; cuBLAS is linked only by the kernel micro-benchmark `native_cuda_n4_bench` as a
baseline. The reference backend is linked by separate comparison targets
(`native_ref_check`, `ref_tokenize`) built in `build-hb`. The tokenizer is still the
reference backend's (`ref_tokenize`, used to prepare token files), which is why the README
does not yet describe HOUSHO as fully native.

## Reproduce

```
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-native -j
M=Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
build-native/native_cuda_model_check $M tests/data/code.tokens --tokens 96            # GPU vs CPU reference
build-native/native_cuda_model_check $M tests/data/code.tokens --tokens 32 --bench 1,8,32,64 256
build-native/native_moe_dump $M tests/data/code.tokens /tmp/code --tokens 96 --hidden 8  # CPU reference dump
build-native/native_cuda_layer_check $M 3 /tmp/code tests/data/code.tokens             # one layer
```
