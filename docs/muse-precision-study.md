# Numerical precision of the Muse Glimmer CUDA backend: source and amplification (branch `muse-prec`)

Status 2026-12-25. One A100 80GB, passively cooled. Every statement is **MEASURED** (log named), **EMULATED** (CPU
emulation of the engine's arithmetic, `scripts/prec/emu.py`), **ESTABLISHED** (measured and confirmed by an
independent second experiment) or **HYPOTHESIS**. One run each unless stated. Numerical accuracy, inference speed
and an agent's problem-solving ability are three different axes: nothing here is about the third. The acceptance
limits were fixed beforehand and are unchanged: mean |dlogit| <= 0.015, max <= 0.05 (short) / 0.5 (long), top-1
>= 99.5 % with flips only at reference margins < 0.05, hidden relative L2 <= 3e-3.

Configurations: **A** scalar float32 linears + float32 K/V, **B** scalar + float16 K/V, **C** Tensor-Core (TC)
linears + float32 K/V, **D** the default (TC linears + float16 K/V). **ref32**: the float32 CPU pass (reference B,
`tools/torch_ref.py` arithmetic; `emu.py` without rounding differs from it by 1.4e-5 max logit). **f64**: the same
pass in float64 (`emu.py --f64 1`), the yardstick for float32 passes.

## 0. Result

1. **Source (ESTABLISHED):** two ordinary rounding steps of relative size 1e-4, present at every position and
   layer: the float16 cast of the *input activations* of the TC linears (0.6..1.8e-4 of a product's output) and
   the float16 storage of K and V (2..4e-4 on the attention output). Nothing else in the TC linear loses
   precision: weight form exactly 0, float32 accumulation 9e-8, `mma` against ideal 1e-7.
2. **Amplification (ESTABLISHED):** no operation creates the outliers. The exact model multiplies a small residual
   error at some positions: in float64, noise of relative size 1e-9 on the residual after layer 16 shrinks to
   0.5e-9 at the median position and grows to 200e-9 at the worst (layer 45); the seven known problem positions
   are all in that tail. The loop runs through the attention probabilities and the feed-forward branch together,
   in local and global layers alike, between layers ~19 and ~46.
3. **A/B/C/D interaction (MEASURED):** the errors of B and C are uncorrelated (cosine 0.00), D has the size of
   their sum plus a growing non-linear term; nothing cancels. D's smaller maximum on the 2,675-token prompt (0.51
   against 0.84 / 0.94) was a tail sample: on the four other long prompts D has the largest mean.
4. **The default fails the fixed limits on all four new long prompts** (section 5): code 1,499 tokens max 3.55;
   Japanese 3,099 tokens mean 0.0154 / max 2.46; agent transcript 4,199 tokens mean 0.0172 / max 2.88, top-1
   99.38 %, 12 flips at reference margins >= 0.05 (one at 2.2); documents 8,699 tokens max 2.85, 4 such flips.
   The 615-token prompt (400 positions generated) passes.
5. **Smallest fix found that passes every limit on every prompt measured:** float32-grade precision in *both*
   sources: `HOUSHO_MUSE_TC_SPLIT=all` (new, default off: activations as two float16 terms, two TC products) +
   `HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc` (existing diagnosis switches: float32 K/V rows read by the TC
   attention as two float16 terms). Cost (MEASURED): decode step 2.44x / 2.29x / 1.83x / 1.88x slower at
   1 / 8 / 32 / 64 rows, prompt chunk 1.80x slower, K/V memory 2x. Either half alone does not help at all.
   With the split in layers 0..39 only: 2.32x / 2.17x / 1.69x / 1.74x and 1.65x. Not proposed as a default.
   No cheaper selective placement was found: every product class and the early layers are needed (section 4).
6. **Reference B is itself wrong by up to 0.3 logit at sensitive positions of long prompts** (against f64): it
   computes the RoPE angle in float32, the engine in float64. Against f64 the fix is at mean 0.0001, max 0.03.

## 1. Interaction of the two error sources (task 1)

2,675-token prompt, residual after every layer and all logits of A, B, C, D (slot 801; `scripts/prec/interact.py`,
`results/muse-prec/interact_long2675.log`). MEASURED. e_X = X - A.

| | A | B | C | D |
|---|---|---|---|---|
| abs dlogit at the reference top-20, mean | 0.00009 | 0.00482 | 0.00389 | 0.00590 |
| median / p99 / p99.9 | 0.00002 / 0.0011 / 0.0047 | 0.0018 / 0.053 / 0.209 | 0.0019 / 0.037 / 0.142 | 0.0026 / 0.059 / 0.224 |
| max (position) | 0.014 (1882) | 0.836 (1882) | 0.939 (1882) | 0.510 (964) |
| positions above 0.05 / 0.1 / 0.2 / 0.5 | 0 | 104 / 40 / 14 / 3 | 73 / 22 / 7 / 1 | 143 / 45 / 18 / 1 |
| residual error against A, median position, layer 0 / 19 / 47 | - | 0.8 / 2.3 / 5.5 e-4 | 0.8 / 2.6 / 6.3 e-4 | 1.2 / 3.4 / 8.2 e-4 |

* cos(e_B, e_C) per position: median +0.007 .. -0.05 in every layer; |e_B + e_C| / (|e_B| + |e_C|) = 0.71
  (0.707 = orthogonal); |e_D| / |e_B + e_C| = 0.97 .. 1.01. The same positions are sensitive in all three
  (Spearman of the per-position maxima 0.69 .. 0.78) and in A against the reference (A-D 0.80 at layer 40).
* Non-linear term |e_D - e_B - e_C| / |e_B + e_C|: 0.84 at layer 0, 1.0 at layer 6, 1.26 at layer 40; the cosine
  of e_D with e_B + e_C falls from 0.65 to 0.22. From layer 6 on D is not the sum of the two error vectors but a
  third draw of the same size: the propagation is non-linear already for errors of 1e-4.
* **The cancellation hypothesis is refuted.** Every distribution statistic of D is the largest; only the single
  maximum is smaller, and an emulation of D's arithmetic gives the same statistics with max 0.83 (EMULATED).

## 2. Where the Tensor-Core linear loses precision (task 2)

Probe in the engine (diagnosis only, `muse_diag_dump --lin`): input rows, TC output and scalar-kernel output of
all 8 products in all 52 layers at 53 positions of the 2,675-token prompt, every stage recomputed in float64
(`scripts/prec/lin_stages.py`; `results/muse-prec/lin_stages_long2675.md`, slot 802; the probe run's logits are
bit-equal to the default). MEASURED. Loss = RMS difference / RMS of the exact output row, median over layers.

| product | weight form | float16 activations | float32 accumulation | real `mma` vs ideal | TC total | scalar kernel | problem / control positions |
|---|---|---|---|---|---|---|---|
| q | 0 | 9.6e-5 | 8.6e-8 | 7.8e-8 | 9.6e-5 | 1.9e-7 | 1.00 |
| k | 0 | 1.1e-4 | 8.7e-8 | 8.4e-8 | 1.1e-4 | 1.9e-7 | 0.95 |
| v | 0 | 1.3e-4 | 9.4e-8 | 8.8e-8 | 1.3e-4 | 2.0e-7 | 0.97 |
| gate | 0 | 6.2e-5 | 8.1e-8 | 6.8e-8 | 6.2e-5 | 1.8e-7 | 1.05 |
| attention output | 0 | 1.4e-4 | 8.4e-8 | 1.2e-7 | 1.4e-4 | 2.0e-7 | 1.09 |
| ffn gate | 0 | 1.2e-4 | 8.7e-8 | 7.4e-8 | 1.2e-4 | 1.9e-7 | 0.90 |
| ffn up | 0 | 1.8e-4 | 1.0e-7 | 9.1e-8 | 1.8e-4 | 2.3e-7 | 0.98 |
| ffn down | 0 | 1.4e-4 | 1.5e-7 | 1.4e-7 | 1.4e-4 | 2.4e-7 | 0.96 |

* The integer weights with scale and offset are exact; accumulation and block combination cost 1e-7. **The
  float16 cast of the activations is the whole loss**, 500..1000x the scalar kernel's, and it is *not* larger at
  the problem positions (last column). ESTABLISHED by the fix (section 4).
* Rows are heavy-tailed (max / RMS 12..38, up to 99; the 8 largest elements carry 2..32 %, up to 83 %, of the
  rounding energy). Largest |x| 132: no overflow; at most 1.2e-2 of a row lies below the float16 normal range.

## 3. First appearance and amplification (task 3)

**No operation creates the outliers (ESTABLISHED, two methods).** (1) Teacher-forced trace of the `tc`-attention
dump, layers 0..33 (`results/muse-prec/trace_tcattn_long2675_layers0-33.md`): the error an operation adds to its
own input is ordinary at the problem positions in every layer (k 0.5..1.5, v 1.1..1.4, attention 0.5..1, K/V cast
2..4, layer output 0.5..1, all x 1e-4). (2) Reverse injection in the engine (`muse_diag_dump --inject`: the exact
residual fed into GPU layers 19-23, 25-27, 31, 35-37; slot 806, `results/muse-prec/inject_default_long2675.log`):
the layer's own output error is 1.5..2.7e-4 at the problem positions, as everywhere (median 1.35..1.65e-4, max
3.9e-4), while the chained error of D there is, x 1e-4: position 1882: 11.5 (L19), 31.8, 61.9, 93, 190 (L23),
834 (L31), 1,029 (L37); 964 and 1856 leave the crowd at L25, 2078 at L27, 2420 and 2441 at L35; control median
3..9 in all layers. Under A (float32 noise only) the same positions grow from 1e-5 to 2e-3.

**The amplifier is the exact model (ESTABLISHED by a float64 experiment without any GPU arithmetic).**
`scripts/prec/sens.py`: Gaussian noise of relative size 1e-9 on the residual after layer 16, propagated in float64
with parts of each layer held at the unperturbed values (`results/muse-prec/sens_long2675_from16.md`). Gain =
relative error / 1e-9 per position:

| after layer | nothing held: median / p99 / max | positions 872 964 1856 1882 2078 2420 2441 | probabilities held: max | V + gate held: max | FFN held: max | attention held: max |
|---|---|---|---|---|---|---|
| 20 | 0.65 / 0.9 / 2 | 1 1 1 2 1 1 1 | 1 | 2 | 2 | 1 |
| 30 | 0.41 / 6.2 / 47 | 3 2 3 47 2 3 2 | 10 | 48 | 4 | 3 |
| 39 | 0.40 / 14.9 / 72 | 24 16 26 60 12 70 8 | 19 | 115 | 7 | 8 |
| 46 | 0.48 / 21.4 / 198 | 39 31 18 68 21 198 18 | 62 | 180 | 6 | 28 |
| 51 | 0.54 / 11.9 / 91 | 22 14 10 42 12 91 13 | 25 | 129 | 2 | 11 |

* The model contracts an error at most positions (median gain 0.4..0.5) and expands it at a few per cent of them;
  the experiment finds the seven problem positions without being told.
* Holding the attention probabilities removes most of the growth (198 -> 62), holding the feed-forward branch
  nearly all (198 -> 6), holding V and the gate none: the loop is *score error -> softmax -> mixed-in values ->
  feed-forward -> next layer's scores*. One exact layer on the GPU's input error (`scripts/prec/amp1.py`,
  `results/muse-prec/amp1_default_long2675.log`): at position 1882 the attention half grows the error 1.46x (L19),
  2.03x (L20), 1.64x (L21), with exact probabilities 0.96x, 0.98x, 0.93x; the feed-forward half adds 1.2..1.6x.
  The heads responsible spread their weight over several earlier positions (entropy 2.3..4.3); scores are large
  (|q| 43.8, |k| 11.3, score std 4.5), so a relative error of 1e-3 moves a score by 0.02..0.24 and the
  probabilities by up to 6e-2 in total variation. Control positions attend to themselves and contract (0.85..1.0).
* Local (2,048 window, RoPE) and global layers both amplify. No relation to the 64-position pages or the window
  edge: the share of sensitive positions rises smoothly with the index (A: 1 % in 0..511, 25 % in 2,048..2,674).
* Position 872 under `tc` attention: same growth rate as under the default (x 2.3 per three layers) from a
  2.4..5x larger seed at layers 21..24: 9.4 % hidden error instead of 1.2 %, hence the flip at margin 0.218.

## 4. Selective precision (task 4)

New switch, default off, bits of the default unchanged (hash of all logits of the 2,675-token prompt equal to the
muse-spa binary's, slot 806): `HOUSHO_MUSE_TC_SPLIT=<classes>[@layers]` computes the chosen TC products with
x = hi + lo / 4096 (two float16 terms, two products, float32 sum); classes q, k, v, gate, o, fgate, fup, fdown,
head, groups h1, h2, all. Float32 K/V is the existing diagnosis switch. Screen by the final residual (relative L2
against ref32, 2,675-token prompt; MEASURED, slots 806 / 809 / 810, `scripts/prec/quick_hidden.py`):

| arm | all positions | median position | worst position | positions > 3e-3 |
|---|---|---|---|---|
| D (default) | 5.7e-3 | 9.0e-4 | 1.2e-1 | 323 |
| split all, float16 K/V | 5.8e-3 | 6.7e-4 | 2.1e-1 | 249 |
| C: float32 K/V only | 3.2e-3 | 6.4e-4 | 8.6e-2 | 189 |
| split q,k + float32 K/V | 3.2e-3 | 6.2e-4 | 7.5e-2 | 129 |
| split attention side (q,k,v,gate,o) + float32 K/V | 1.2e-3 | 4.5e-4 | 1.8e-2 | 58 |
| split feed-forward side + float32 K/V | 2.3e-3 | 3.9e-4 | 5.0e-2 | 111 |
| split layers 16..43 + float32 K/V | 2.4e-3 | 4.2e-4 | 4.4e-2 | 129 |
| split layers 0..31 + float32 K/V | 4.3e-4 | 3.9e-4 | 3.6e-3 | 1 |
| split layers 0..39 + float32 K/V | 3.4e-4 | 3.2e-4 | 2.1e-3 | 0 |
| **split all + float32 K/V, TC attention on float32 rows (the fix)**; A: 1.0e-4, 8.4e-6, 2.3e-3, 0 | 1.2e-4 | 1.0e-5 | 2.5e-3 | 0 |

* Either source alone leaves the tail (rows 2, 3); no product class and no early layer can be left out; only the
  last 8..12 layers can stay in float16 (EMULATED for K/V as well: float16 everywhere in layers >= 40 only:
  3.7e-4, worst 8.5e-4; layers >= 32: worst 2.3e-3; layers >= 24: worst 1.1e-2).
* Precision sweep (EMULATED: every rounding of D with n significand bits): 11 bits (float16) 7.5e-3 / worst
  1.5e-1; 14 bits 5.8e-4 / 1.5e-2; 17 bits 8.5e-5 / 1.4e-3: linear in the rounding size; 16..17 bits are needed
  for 3e-3 at every position of this prompt. A float16 pair gives 22.

Speed (MEASURED, slot 812: 32 steps per cell, cells started at <= 68 C, 1,410 MHz; the default repeated at the end:
27.4 / 30.8 / 58.8 / 70.6 ms). Whole decode step in ms at a 2,048 prefix, and one prompt chunk:

| arm | 1 row | 8 rows | 32 rows | 64 rows | 1,024-row chunk at 2,048 |
|---|---|---|---|---|---|
| default | 27.7 | 30.8 | 59.8 | 71.2 (899 tok/s) | 761 ms (1,346 tok/s) |
| split all, float16 K/V (not a fix) | 42.9 | 48.5 | 95.7 | 117.5 | 1,252 ms (slot 807) |
| fix | 67.2 (2.44x) | 70.5 (2.29x) | 108.7 (1.83x) | 133.2 (1.88x, 481 tok/s) | 1,368 ms (1.80x, 748 tok/s) |
| fix, split in layers 0..39 only | 63.9 (2.32x) | 66.8 (2.17x) | 100.1 (1.69x) | 123.6 (1.74x, 518 tok/s) | 1,256 ms (1.65x, 815 tok/s) |

The linears double (39.7 -> 80.4 ms at 64 rows); the float32-row TC attention costs 28.5 ms against 4.6 ms at one
row and 38.3 against 20.0 ms at 64 rows. The chunk cells ended at 1,320..1,395 MHz (thermal throttle flag set).
Whole-model float32 (A, diagnosis bound, slot 807): 120 / 192 / 587 ms at 1 / 8 / 32 rows, 22,748 ms per chunk.
Prefill and decode are bit-identical under the fix (615-token prompt, 400 / 400 positions, all logits).

## 5. Multi-prompt evaluation (task 5)

Prompts (`scripts/prec/make_prompts.py`): gen615 (215 prompt + 400 greedy tokens of the default engine, teacher-
forced), long2675 (the study's long prompt), code1500 (C++/CUDA source, no chat template), ja3100 (Japanese
prose), agent4200 (tool definitions, multi-turn agent transcript with JSON and log tool results), doc8700
(English technical documents). Reference: ref32 of the same ids. `scripts/prec/metrics.py`, `table.py`:
limit metric as in `muse_cuda_check` (ids in both top-20s); "live" = the maximum over candidates with reference
probability >= 1e-3; hidden = final residual, all positions together / worst position (number above 3e-3); KL and
TV of the full distributions; sampled token = the same uniform numbers through temperature 1, top-k 64, top-p
0.95, 32 draws per position. The 0.05 maximum is applied to gen615, 0.5 to the others. MEASURED (slots 801-811).

| prompt, tokens | run | mean / max abs dlogit | live max | top-1 %, flips (margin >= 0.05) | hidden: all / worst (positions > 3e-3) | KL mean / max | TV max | sampled token equal % | limits |
|---|---|---|---|---|---|---|---|---|---|
| gen615, 615 | D | 0.00210 / 0.045 | 0.025 | 100.00, 0 (0) | 7.1e-04 / 8.3e-03 (4) | 7.8e-07 / 1.0e-05 | 2.1e-03 | 99.84 | pass |
| gen615, 615 | fix | 0.00001 / 0.000 | 0.000 | 100.00, 0 (0) | 3.0e-06 / 2.3e-05 (0) | 1.8e-11 / 2.9e-10 | 1.1e-05 | 100.00 | pass |
| long2675, 2,675 | D | 0.00583 / 0.488 | 0.510 | 99.96, 1 (0) | 5.7e-03 / 1.2e-01 (323) | 2.4e-05 / 6.1e-03 | 5.1e-02 | 99.52 | FAIL: hidden |
| long2675, 2,675 | A | 0.00009 / 0.014 | 0.009 | 100.00, 0 (0) | 1.0e-04 / 2.3e-03 (0) | 1.1e-08 / 7.2e-06 | 1.6e-03 | 99.99 | pass |
| long2675, 2,675 | fix | 0.00010 / 0.013 | 0.011 | 100.00, 0 (0) | 1.2e-04 / 2.5e-03 (0) | 1.5e-08 / 1.4e-05 | 2.3e-03 | 99.99 | pass |
| code1500, 1,499 | D | 0.00753 / 3.547 | 0.789 | 100.00, 0 (0) | 1.5e-02 / 3.7e-01 (175) | 2.3e-06 / 6.5e-04 | 5.8e-03 | 99.88 | FAIL: max, hidden |
| code1500, 1,499 | A | 0.00010 / 0.078 | 0.013 | 100.00, 0 (0) | 3.8e-04 / 1.2e-02 (2) | 1.3e-09 / 8.2e-07 | 1.4e-04 | 100.00 | pass |
| code1500, 1,499 | fix | 0.00008 / 0.049 | 0.006 | 100.00, 0 (0) | 2.8e-04 / 9.9e-03 (2) | 1.0e-09 / 5.7e-07 | 1.1e-04 | 100.00 | pass |
| ja3100, 3,099 | D | 0.01541 / 2.463 | 2.186 | 99.94, 2 (0) | 1.9e-02 / 6.2e-01 (1549) | 1.3e-04 / 7.2e-02 | 1.7e-01 | 99.26 | FAIL: mean, max, hidden |
| ja3100, 3,099 | A | 0.00021 / 0.401 | 0.143 | 100.00, 0 (0) | 1.1e-03 / 5.6e-02 (5) | 4.8e-08 / 7.3e-05 | 5.4e-03 | 99.99 | pass |
| ja3100, 3,099 | fix | 0.00018 / 0.302 | 0.112 | 100.00, 0 (0) | 8.3e-04 / 4.2e-02 (4) | 1.6e-08 / 7.4e-06 | 1.2e-03 | 99.99 | pass |
| agent4200, 4,199 | D | 0.01721 / 2.880 | 4.459 | 99.38, 26 (12) | 2.1e-02 / 6.1e-01 (1643) | 1.1e-03 / 1.2e+00 | 5.6e-01 | 97.32 | FAIL: mean, max, top-1, flip margin, hidden |
| agent4200, 4,199 | A | 0.00078 / 0.297 | 0.297 | 99.98, 1 (0) | 1.1e-03 / 4.8e-02 (27) | 2.9e-06 / 8.9e-03 | 5.6e-02 | 99.84 | pass |
| agent4200, 4,199 | fix | 0.00083 / 0.325 | 0.325 | 99.98, 1 (0) | 1.1e-03 / 5.2e-02 (26) | 3.3e-06 / 1.0e-02 | 6.0e-02 | 99.83 | pass |
| agent4200, 4,199 | fix, layers 0..39 | 0.00142 / 0.325 | 0.325 | 99.95, 2 (0) | 1.2e-03 / 5.2e-02 (26) | 3.5e-06 / 1.0e-02 | 6.0e-02 | 99.74 | pass |
| doc8700, 8,699 | D | 0.00874 / 2.845 | 4.712 | 99.80, 17 (4) | 1.4e-02 / 4.9e-01 (1799) | 2.6e-04 / 6.4e-01 | 4.6e-01 | 98.77 | FAIL: max, flip margin, hidden |
| doc8700, 8,699 | A | 0.00034 / 0.203 | 0.149 | 99.99, 1 (0) | 8.4e-04 / 4.6e-02 (48) | 6.5e-07 / 7.7e-04 | 1.5e-02 | 99.93 | pass |
| doc8700, 8,699 | fix | 0.00034 / 0.230 | 0.169 | 99.99, 1 (0) | 9.0e-04 / 5.3e-02 (46) | 7.0e-07 / 1.0e-03 | 1.5e-02 | 99.94 | pass |

* All rows, B, C, the selective arms and the ranges inside / beyond the 2,048 window:
  `results/muse-prec/metrics_table.md`. The error grows with the position index on every prompt, without a step at
  2,048 (doc8700, D, mean: 0.0069 in 0..2,047, 0.0095 in 2,048..4,095, 0.0092 beyond). On agent4200 B and C fail
  as D does (max 1.89 / 1.56, 8 / 5 flips at margins >= 0.05).
* Generation positions (gen615, 400 tokens): D mean 0.0023, max 0.045, top-1 100 %: within the limits. The
  hidden limit is applied to all positions together; on that reading D fails it on long2675 too (5.7e-3).
* Top-k 64 set agreement of D: 87 % on long2675, near-ties around rank 64 (probability mass of the non-shared
  candidates 4e-5 on average, max 4.4e-3); 71 % on agent4200 with 3.3e-4 on average and up to 6.4e-2.
* On agent4200 the default's argmax differs from the reference at 26 of 4,199 positions (12 at margins >= 0.05)
  and the sampled token at 2.7 % of the draws. This is agreement with the reference pass, not output quality.

**The reference's own error (MEASURED against f64).** gen615: ref32, A and the fix all differ from f64 by 1.4e-6
in the hidden state. On the long prompts the float32 reference is the least accurate float32-grade pass:

| against f64 | ja3100: mean / max abs dlogit | hidden all / worst | agent4200: mean / max abs dlogit | hidden all / worst (positions > 3e-3) |
|---|---|---|---|---|
| ref32 (reference B's arithmetic) | 0.00020 / 0.319 | 9.0e-4 / 4.4e-2 | 0.00080 / 0.315 | 1.1e-3 / 5.0e-2 (28) |
| ref32 with float64 RoPE angles | - | 1.3e-4 / 6.7e-3 | - | 8.0e-5 / 3.3e-3 (1) |
| A | 0.00003 / 0.082 | 2.5e-4 / 1.2e-2 | 0.00008 / 0.039 | 1.2e-4 / 5.4e-3 (1) |
| fix | 0.00007 / 0.033 | 1.2e-4 / 3.1e-3 | 0.00012 / 0.023 | 1.2e-4 / 2.7e-3 (0) |
| D | 0.01545 / 2.459 | 1.9e-2 / 6.2e-1 | 0.01690 / 2.872 | 2.1e-2 / 6.1e-1 (1629) |

The reference multiplies position and frequency in float32 (`tools/torch_ref.py`, `rope_interleaved`); the engine
uses float64 angles. The 0.3..0.4 maxima of A and of the fix in the table above are therefore the reference's
error. D's numbers do not change: its hidden error is about 20x the reference's (25 flips against f64 on agent4200).

## 6. Reproduction

`tests/muse_diag_dump.cpp` (`--dump --layers`, `--lin`, `--inject`, `--gen`, `--tbt`); `scripts/prec/` (`emu.py`:
emulator, ref32, f64; the scripts named above; GPU slot scripts `slots/801..812`). Logs and metric files:
`results/muse-prec/`. Dumps (not in the repository): `housho-ext/muse-study/ref/prec/`.

## 7. Unverified / open

* The fix uses two switches that muse-spa marked DIAGNOSIS ONLY (`HOUSHO_MUSE_KV_F32`: one pool, no ring, twice
  the page size; the float32-row form of the TC attention). Verified under it: accuracy on the six prompts,
  prefill = decode bits on one 615-token prompt. NOT verified: batch / chunk / fork invariance, K/V ring, eviction
  and host pages with float32 rows, graph capture, long runs, contexts above 8,699 tokens, speed at 8K / 32K
  prefixes (the attention share grows with the prefix; measured at 2,048 only), agent benchmarks.
* A per-layer K/V width (float16 rows in layers >= 40) is emulated only; the engine has one width for all layers.
* HYPOTHESIS, nothing built: an exact integer path for the activations on Tensor Cores, or a second term only for
  the largest elements of a row, could cut the 2x of the linears.
* Amplification was analysed on one prompt from layer 16 on; which content makes a position sensitive is
  described, not explained. The other prompts were measured end to end only, one prompt per kind. f64 passes
  exist for gen615, ja3100 and agent4200 only. `muse_cuda_check` applies the hidden limit per layer to short
  prompts (reading used here: section 5). Each speed cell is one run of 32 steps on a shared host (load 15..30).
* What these differences do to an agent's task success was not measured and is not claimed.
