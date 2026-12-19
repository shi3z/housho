# Native engine: correctness against the reference backend

Status of the from-scratch engine in `src/native` (no llama.cpp or ggml code in it).
The patched llama.cpp backend in `reference/llama-backend` is used for numerical
comparison only and is linked by test programs, never by the engine.

## What exists

| Part | File | State |
|---|---|---|
| GGUF reader (metadata, split files, mmap) | `src/native/gguf.cpp` | done |
| Decoders: F32, F16, BF16, Q8_0, Q6_K, IQ4_NL, IQ4_XS, IQ3_S | `src/native/gguf.cpp` | bit-identical to the `gguf` Python package on slices of the real checkpoint (`results/native/dequant_check_real.txt`) |
| Scalar CPU reference of the whole model, one token per call | `src/native/qwen38_ref.cpp` | compared below |
| CUDA engine | – | not started; no GPU work while the old-backend benchmark is running |

## How the comparison is done

`tests/native_ref_check.cpp` evaluates the same token string in both implementations and
compares, at every position, the wide residual after each of the layers, the experts
chosen by each router and the logits.

Two options matter on the real checkpoint:

* `--teacher`: each native layer starts from the backend's residual of the layer before,
  so a difference in one layer is measured on its own and does not travel on.
* `--backend-rounding`: the native code rounds activations before products with quantized
  weights the way the llama.cpp CPU backend does (8-bit codes in blocks of 32 or 256 with
  one scale each, bfloat16 for BF16 weights). The engine itself never does this.

## Findings

1. **Tiny random-weight model (float32 weights).** Free running, 10 seeds x 400 tokens:
   top-1 equal at all 4000 positions; 5 positions differ by more than 2e-3 in the logits,
   where two block or expert scores are within rounding of each other. Teacher forced:
   0 of 1600 expert sets differ, delta-net layers agree to 8e-7.

2. **Real checkpoint, the difference that first shows at layer 2 to 4 of position 0.**
   It is not an implementation error. The chain of evidence:
   * with the backend's rounding reproduced, layers 0 and 1 agree to 3e-7;
   * at layer 2 the projections with float32 weights (`ssm_alpha`, `ssm_beta`) still agree
     to 1e-6, while those with Q8_0 weights (`attn_qkv`, `attn_gate`) differ by 1e-4 in
     more than half of their outputs;
   * the backend's own rounding routine, given the native activation, produces the same
     8-bit codes and scales as the native emulation (0 of 2560 differ), and the backend's
     own dot product on those codes equals the native result to 1e-6.

   So the two runs feed inputs that differ in the last float32 digits, and the 8-bit
   rounding of activations turns such a difference into whole quantization steps. From
   there it grows through the layers until routers choose different experts.

3. **Real checkpoint, later positions.** Free running, the differences are larger because
   the recurrent states and cached keys carry them forward. Teacher forced with the
   backend's rounding, every layer type agrees within the rounding noise at all positions
   tested, including the PLE layer and the attention layers; the numbers are in
   `results/native/ref_check_real_cpu.txt`:

   | 24 positions, seed 2 | teacher + rounding | teacher | rounding | neither |
   |---|---|---|---|---|
   | worst layer, delta-net | 2.8e-3 | 1.0e-1 | 4.1e-1 | 5.3e-1 |
   | worst layer, attention | 3.9e-2 | 8.0e-2 | 3.8e-1 | 6.9e-1 |
   | expert sets that differ (of 1152) | 6 | 123 | 587 | 673 |
   | logits, max abs difference | 5.2e-6 | 0.50 | 2.8 | 3.2 |
   | top-1 equal (of 24) | 24 | 24 | 22 | 20 |

   In a 6-position run looked at layer by layer, the one layer above 1e-2 was the layer
   whose router picked a different expert set; all other layers stayed below 7e-3
   (attention) and 3e-3 (delta-net). The same attribution is assumed, not checked
   layer by layer, for the 3.9e-2 of the 24-position run.

4. **Cost of the backend's activation rounding.** Teacher forced without the emulation,
   i.e. native float activations against the backend's 8-bit activations, single layers
   differ by up to several percent and roughly one router in ten chooses a different
   expert set. This is a property of the llama.cpp CPU path, measured here; the native
   engine keeps activations in floating point and does not copy it.

## Context memory and fork (native, CPU)

`src/native/context.cpp` holds attention keys, values and indexer keys in fixed-size
physical pages counted by reference; each sequence reaches them through its own page table.
A fork copies the page table and the recurrent state; no key or value is copied. Appending
to a shared, partly filled last page first copies that page (copy on write). Recurrent
state (delta-net state, convolution windows, PLE window) is held by value per sequence and
is never shared.

`tests/native_fork_test.cpp` compares every checked step of a forked sequence with a fresh
sequence fed the same tokens from position 0. The requirement is bitwise equality. Tiny
model, 5 seeds x 2000 random step/fork/release transitions plus fixed cases (fork inside a
page, at a page boundary, beyond the indexer budget, nested fork with the ancestors
released): 0 failures in about 450 comparisons per seed
(`results/native/fork_test_tiny_cpu.txt`). Not yet run on the real checkpoint.

## N4 weight layout (native, CPU)

IQ4_NL, IQ4_XS and IQ3_S all decode to `scale(group of 32) * table[4-bit code]`.
`src/native/layout.cpp` re-arranges them into a code plane, a scale plane and a 16-entry
table. `tests/native_layout_test.cpp` finds the decoded values bitwise equal to the GGUF
decoding on 8 tensors x 8.4M values of the real checkpoint
(`results/native/n4_layout_check_real.txt`). With a float32 scale plane IQ3_S grows from
31.6 to 45.9 GiB over the whole checkpoint; a compact scale plane (float16 per 256 plus
4 bits per 32, as in the file) would keep it lossless at about 4.2 bits per weight. Which
of the two the GPU kernels use is open until they are measured.

## Limits of what has been checked

* Random token strings up to 24 positions on the real checkpoint (CPU only), so the
  sparse selection of the attention layers (active beyond 2051 positions) is exercised
  on the tiny model only.
* One sequence at a time. Batching, context fork and continuous batching of the native
  engine do not exist yet.
* The comparison target on the real checkpoint is the CPU path of the backend. Nothing
  here has been run on the GPU.
