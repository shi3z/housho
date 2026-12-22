# HOUSHO on Muse Glimmer 1.5 30B (native CUDA port)

Status: design, 2026-12-21. Nothing here is implemented or measured yet.

Goal: replace the Qwen3.8 Flash Next engine path with Muse Glimmer 1.5 30B, written natively (no llama.cpp, GGML,
PyTorch or ExecuTorch in the engine), and measure how far one A100 80GB goes. Keep the HOUSHO runtime above the
engine (scheduler, virtual context, thought fork, verifier search, ledger).

## Sources of truth

| What | Where |
|---|---|
| Weights | `meta-models/Muse-Glimmer-1.5-30B` (safetensors, BF16, 12 shards, 59.6 GB incl. vision tower) |
| Math | `transformers/models/muse_glimmer/modeling_muse_glimmer.py` (the model's own implementation) |
| Draft model | `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash2DraftModel`, 5 layers, 5.5 GB) |
| Serving behaviour | `meta-models/muse-inference` (Apache-2.0), read for semantics only: it is a launcher; the compute is ExecuTorch's `muse_glimmer_batching_worker` and contains no kernels to reuse |

llama.cpp is not used, not even as a numerical reference. The reference is our own CPU implementation of the
transformers math, plus (test time only, off the engine path) logits dumped from the official transformers code.

## Model (text part)

52 layers, hidden 6656, dense SwiGLU FFN 19968, 32 query heads, 2 KV heads, head_dim 128, vocab 202048.
Layer types repeat `S S S F` (13 times): `S` sliding window 2048 with RoPE (theta 500000), `F` full attention, NoPE.

Per layer, with `cnorm(x) = rms(x, eps) * (1 + w)` (centered norm, computed in float32):

```
h  = cnorm_eps1e-5(x, input_layernorm)
q,k,v = q_proj h, k_proj h, v_proj h              # HF layout: RoPE is rotate_half, no un-permute needed
q = rms(q) * 3.87 ; k = rms(k)                    # scale-less RMS per head, eps 1e-5; qk_scale_factor on q only
q,k = rope(q,k) if layer is S else (q,k)          # rotate_half, inv_freq = 500000^(-2i/128)
a  = softmax(q k^T / sqrt(128)) v                 # causal; S layers: only the last 2048 positions
a  = a * sigmoid(gate_proj h)                     # output gate, before o_proj
x  = x + cnorm_eps1e-8(o_proj a, post_attention_layernorm)
f  = down( silu(gate_proj g) * up g ),  g = cnorm_eps1e-5(x, pre_feedforward_layernorm)
x  = x + cnorm_eps1e-8(f, post_feedforward_layernorm)
```

Embedding: `rms_noscale(embed_tokens[id], eps 1e-5)`. Final: `rms(x) * norm.weight` (plain weight, not centered),
`logits = lm_head x`, then `logits = T * tanh(logits * 0.19611613513818404 / T)` with `T = 20`.

## Why one GPU is a good fit

- KV: 2 heads x 128 x (K+V) x 2 B = 1 KiB per token and layer. 39 `S` layers stop growing at 2048 positions, only
  13 `F` layers grow: about 13 KiB per token beyond the window. 100k tokens is about 1.3 GB.
- Weights dominate: about 58 GB in BF16, so a single sequence decodes at roughly HBM bandwidth / 58 GB (about 30 tok/s
  on an A100 80GB). Dense layers batch cleanly: reading the weights once serves every sequence in the step.
- Quantised weights (INT4) cut that read by about 3.5x and are the main lever; the format is our own, converted
  from the safetensors by a HOUSHO tool.

## What the fusion takes from muse-inference

| Idea | Use in HOUSHO |
|---|---|
| DFlash speculative decoding (draft block of 16, `dflash_n_draft` 15, draft is a 5-layer model reading target hidden states) | Phase 4: draft proposes, one batched target pass verifies. Fits the scheduler as a branch that is usually accepted. |
| KV storage `q4_1` | Optional KV format for the 13 full layers (long contexts, many agents). |
| `reasoning_effort` low/medium/high/xhigh passed to the chat template | Runtime thinking budget keys off the same field. |
| OpenAI-compatible `/v1/chat/completions` with tool-call parsing (`atem`) | `housho-serve` accepts the same request fields. |
| Chat template of the checkpoint (`chat_template.jinja`) | Implemented natively, tested against the Jinja output. |

The fork/VCM machinery of HOUSHO needs no recurrent state any more (no delta-net): a fork shares KV pages of the 13
full layers and the 39 window rings.

## Phases

1. **Loader and reference.** safetensors reader (mmap, no dependencies); CPU reference of one decode step
   (BF16 weights, float32 math); logits compared to the official transformers code on a short prompt.
2. **CUDA engine, BF16.** dense GEMM (cuBLAS or own), window/full attention, gate, norms, softcap; bitwise-stable
   batch invariance test as in the existing engine; first single-GPU number on GPU 4.
3. **INT4 weights.** Own group-quantised format and fused dequant GEMM kernels; perplexity check against BF16.
4. **DFlash.** Draft model on the same GPU; acceptance-length measurement.
5. **Runtime fusion.** Scheduler, virtual context, thought fork and ledger on the new engine; `housho-serve`
   API fields above.

Each phase ends with a measurement written into `docs/`, with what was and was not shown.

## What is lost with the delta-net state (arithmetic from the config, not measured)

- Qwen3.8 keeps a fixed 58.6 MiB recurrent state per sequence. Glimmer's 13 full layers grow by about 13 KiB per
  token: 100k tokens is 1.3 GB per sequence, so 64 agents at 100k do not fit one 80 GB GPU next to 58 GB of weights.
- Decode reads that KV every step: 64 sequences x 100k tokens is about 83 GB per step, more than the weights.
  Many agents with long contexts are the bad case for this model on one GPU.
- The 39 window layers are fixed in size but not small: 39 x 2048 x 1 KiB is about 80 MiB per sequence, as much as
  the recurrent state it replaces. A fork still has to copy or copy-on-write them.
- Prefill of the 13 full layers is quadratic in context length.

Gained: KV can be cut back or shared at any position, a recurrent state only at snapshot points. That helps the
rebuild after compaction (86 to 87 % of prompt tokens in the 17-agent test), forks in the middle of a thought, and
DFlash, which must roll back rejected draft tokens.

## Phase 1 result (2026-12-21)

- `glimmer_inventory`: all 1436 tensors of `meta-models/Muse-Glimmer-1.5-30B` open through the own safetensors reader;
  the 52-layer text model has every expected tensor, BF16, expected shapes, no non-finite value (55.71 GB text part).
- `glimmer_ref_check`: the CPU reference (`src/native/glimmer_ref.cpp`, float32 math, BF16 weights) against logits and
  residual streams dumped from the official transformers code (`scripts/glimmer_ref_dump.py`, GPU, bfloat16 at every
  operation) on a 52-token prompt of code, English and Japanese: top-1 equal at 52 of 52 positions; relative L2 error
  0.1 % at the embedding, 0.4 to 1.1 % through layer 25, 4.5 % at layer 50, 1.0 % on the logits (max 2.5 logit).
  Not shown: which side is closer to exact arithmetic. The growth with depth is what bfloat16 rounding of the
  official run would give, but no float32 run of the official code was made to separate the two (it needs 120 GB).
  One prompt only; the sliding window (2048) is not exercised by 52 tokens.

## Phase 2 result (2026-12-21): BF16 CUDA engine, first version, one A100 80GB (GPU 4)

Code: `src/native/cuda/glimmer_gpu.cu`, test `tests/glimmer_gpu_check.cpp`. cuBLAS GEMMs on BF16 weights (q|k|v|gate and
gate|up fused), float32 residual stream, own kernels for norms, RoPE, attention (one block per item and head, 4 warps
over the keys, online softmax), SwiGLU, softcap, argmax. KV cache bf16: sliding layers keep a ring of 2048 + max step
tokens, the 13 full layers keep `ctx_max` positions. 57.5 GB on the GPU for weights and buffers, plus 8.3 GB of cache
for 64 sequences at ctx 3490.

Correctness against the official transformers values (bfloat16 everywhere on its side):

| Prompt | Top-1 | Logits rel L2 | Layer 50 rel L2 |
|---|---|---|---|
| 52 tokens (code, English, Japanese) | 51 of 52, the other inside a 0.25 logit tie | 0.0104 | 0.045 |
| 3,426 tokens of this repository's docs (past the 2,048 window; the ring wraps), last 64 positions | 64 of 64 | 0.0123 | 0.050 |

The errors equal those of the float32 CPU reference to three digits, so the GPU path adds nothing visible beyond
bfloat16 rounding. Decode (one token per step) against the same prompt as prefill: mean rel L2 0.0029, 0 top-1 changes in
13 positions, worst row 0.0147; the noise floor measured by running the same prompt inside a larger batch is 0.0084
(worst row), and the test accepts twice that. Two identical sequences in one step give identical logits.
Not shown: decode past 2,048 positions against the official values; several sequences with different lengths in
one step against the official values; any prompt other than these two.

Speed (GPU work of one step, cache of zeros, positions near 100, so attention is almost free here):

| Batch (one token each) | ms/step | tok/s |
|---|---|---|
| 1 | 39.5 | 25 |
| 8 | 39.8 | 201 |
| 16 | 40.5 | 395 |
| 32 | 43.5 | 736 |
| 64 | 47.3 | 1,353 |

Weights are 57.5 GB, so 39.5 ms is about 1.46 TB/s of the A100's 1.94 TB/s. Prefill of the 3,426-token prompt: 1,289 tok/s,
with an attention kernel that is not tuned. These are short-context numbers: they say nothing about long contexts
with many sequences, where the KV read grows (see above).

## Phase 3 result (2026-12-21): INT4 weights

Format (`include/housho/native/cuda/glimmer_i4.h`, `src/native/cuda/glimmer_i4.cu`): group-wise asymmetric 4-bit codes
(`w ~ (code - zero) * scale`, group 128, zero as a 4-bit integer, scale float16), 4.19 bits per weight stored. The clip
range of each (row, group) is the least-squares best of 16 candidates (plain round-to-nearest, no GPTQ/AWQ compensation).
Quantisation runs on the GPU when the engine loads (about 1.3 s of kernel time; the load is dominated by reading the
checkpoint, 18 s). The codes are stored in the register order of the A operand of `mma.m16n8k16` (bf16), so a warp reads
512 contiguous bytes and needs no shuffling. Embeddings stay bf16; every projection and the output head are INT4.
The fused kernel (1 to 64 tokens) turns codes into exact integers `code - zero` (bf16 magic-number trick), multiplies on the
tensor cores, and applies the scale to the float32 accumulators; more than 64 tokens: dequantise to bf16 and use cuBLAS.

Kernel checks (`glimmer_i4_check`, random weights, no checkpoint): the fused GEMM equals an independent host decode of the
stored codes in exact arithmetic to rel L2 1e-7 for n = 1, 3, 8, 9, 16, 17, 32, 33, 64; two runs on the same input are
bitwise equal; the dequantiser equals the host decode bitwise. Because the integer part is exact and the accumulation order
per row does not depend on the batch, decode and prefill logits of a prompt are identical up to 1e-3 inside the fused range
(0.0000 to 0.0056 measured), better than the bf16 path (0.0147).

Quality (`glimmer_ppl`, three token sets of 8,192 tokens each, teacher forcing; BF16 engine as the reference):

| Weights | Perplexity (en / code / ja / mean) | Top-1 equal to BF16 | GPU memory |
|---|---|---|---|
| BF16 | 6.965 / 1.701 / 4.033 / 3.629 | | 56.9 GB |
| INT4 g128 | 7.436 / 1.754 / 4.215 / 3.803 (+4.8 %) | 91.5 % | 18.3 GB |
| INT4 g128, output head bf16 | 7.421 / 1.752 / 4.199 / 3.794 (+4.5 %) | 91.8 % | 20.3 GB |
| INT4 g64 | 7.316 / 1.739 / 4.190 / 3.763 (+3.7 %) | 92.4 % | 18.9 GB |

The output head costs 0.3 % perplexity as INT4, so it stays INT4. The sets are this repository's documentation, source and
the Japanese lines of its files: small, one domain each, and "ja" is mostly mixed with English identifiers. Against the
official values, the 52-token prompt gives logits rel L2 0.095 and top-1 49 of 52 (BF16: 0.010 and 51 of 52). No task
benchmark was run on INT4, so how much the 4.8 % perplexity costs on agent tasks is not known.

Speed (`glimmer_decode_bench`, one A100, GPU time per step, graphs of whole steps for up to 64 items):

| Batch | Context 100: BF16 | Context 100: INT4 | Context 3,000: INT4 |
|---|---|---|---|
| 1 | 36.0 ms, 27.8 tok/s | 16.2 ms, 61.9 tok/s | 35.8 ms, 27.9 tok/s (BF16: 54.6 ms, 18.3 tok/s) |
| 8 | about 39 ms, 205 tok/s | 17.1 ms, 467 tok/s | |
| 16 | about 40 ms, 403 tok/s | 21.9 ms, 731 tok/s | 43.7 ms, 366 tok/s (ctx 8,000: 55.3 ms, 289 tok/s) |
| 32 | about 43 ms, 750 tok/s | 35.7 ms, 898 tok/s | ctx 8,000: 79.4 ms, 403 tok/s |
| 64 | about 47 ms, 1,373 tok/s | 60.2 ms, 1,063 tok/s | |

What this shows and what it does not:
- INT4 is 2.2x faster than BF16 at batch 1 and 8 and still ahead at 32, but **slower at batch 64** (the fused kernel is
  compute-bound there at about 22 % of tensor-core peak; each block re-reads the whole activation tile). BF16 weights win
  there if the memory is available.
- Projections take 14.1 ms of the 16.2 ms at batch 1: 15.3 GB at about 1.1 TB/s, against 1.4 to 1.5 TB/s reachable.
  Found and fixed on the way: two-pass scalar norms (4.3 ms per step) and a per-iteration wait on the activation tile
  (latency bound; processing two 64-column blocks per iteration cut the projections by 18 %).
- **Long context is now the bottleneck, in both formats**: at 3,000 positions the step takes 19 to 20 ms more. The attention
  kernel puts one block (4 warps) on each (token, head), so a single sequence uses 32 of 108 SMs and every warp walks its
  keys serially. Numbers at context 100 say nothing about agent workloads. The fix is flash-decoding style splitting of
  the keys over many blocks; not done.
- Memory: INT4 leaves about 60 GB for caches: KV of 13 full layers is 13 KiB per token and the 39 window layers 100 MiB per
  sequence, so 64 sequences at 8,000 positions need about 12 GB.

## Phase 3b: split-key attention

`k_attn` now splits the keys of each (item, head) over S blocks (S = 16 for fewer than 4 items, 8 up to 15, 4 from 16;
fixed per graph, keys interleaved over the 4*S warps), and `k_attn_merge` combines the partial softmax states in a fixed
order, so results stay deterministic. Checks against the official dumps are unchanged (BF16 engine, 3,426-token prompt:
top-1 64/64, logits rel L2 0.0101; 52-token prompt 51/52 + 1 tie, 0.0108; two identical sequences identical).

INT4 decode step on one A100, before -> after: batch 1, context 3,000: 35.8 -> 16.9 ms (59 tok/s; context 100: 15.5 ms);
batch 16, context 3,000: 43.7 -> 35.5 ms (450 tok/s); batch 16, context 8,000: 55.3 -> 43.2 ms (370 tok/s).
Still open: at batch 16 about 14 ms of the step is attention, because the 16 query heads sharing a KV head each read the keys
again (L2 helps, but a kernel that handles a whole KV group per block would read them once); prefill attention
(1,310 tok/s for 3,426 tokens) is untouched.
