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
   1 / 8 / 32 / 64 rows, prompt chunk 1.80x slower, K/V memory 2x. Either half alone leaves the tail.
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

---

# Part II (stage 2, 2026-12-25): cost of precision by component, a ring-capable high-precision arm, a third configuration

Same labels as part I (MEASURED / EMULATED / ESTABLISHED / HYPOTHESIS / ARITHMETIC = follows from sizes or counts,
nothing run). The default is unchanged by everything below: every new behaviour is behind a default-off switch and
the default's logits were compared bit for bit with the muse-spa dump on every new binary (slots 813, 824). The
fixed limits are those of part I. Numerical accuracy, speed and an agent's task success remain three axes; the
third is measured by the integration lane, not here.

## 8. References: which numbers use which

Part I compared against **ref32**, the float32 CPU pass of `tools/torch_ref.py`. Section 5 of part I showed that
ref32 itself is wrong at sensitive positions because it forms the RoPE angle `pos * inv_freq` in float32. Stage 2:

* `tools/torch_ref.py` (study tools, outside this repository; patch in `scripts/prec/torch_ref_rope64.diff`, the
  original kept as `torch_ref.py.orig-20261225`) has an explicit mode `rope64`: angle, sine and cosine in float64.
  The default mode is unchanged. Old outputs are untouched (`ref/*.torch.json`); `rope64` outputs are in
  `ref/rope64/`. `emu.py --rope64 1` is the same arithmetic for whole prompts: its last-position residual on the
  2,675-token prompt differs from the tool's by 2.5e-6 relative L2 (MEASURED; different thread counts, not bit
  identical), and both are 2.3e-6 from the float64 pass.
* Three references now exist for all six prompts (CPU): **ref32** (`<prompt>_exact`, float32 angle: the old one),
  **ref32a** (`<prompt>_rope64`, float32 pass with float64 angles: what a correct float32 implementation computes)
  and **f64** (`<prompt>_f64`, everything in float64: the yardstick).
* **Every number of part I is against ref32. Every number of part II is against f64 unless it says ref32a.**
  The old metric files (`results/muse-prec/metrics/`) are kept; the new ones are in `results/muse-prec/metrics2/`
  (`<prompt>.<reference>.<tag>.json`).

The same runs against the three references (MEASURED runs, `results/muse-prec/reference_table.md`; mean / max
|dlogit| of the limit metric, hidden relative L2 over all positions):

| prompt | run | vs ref32 (old) | vs ref32a | vs f64 |
|---|---|---|---|---|
| code1500 | default | 0.00753 / 3.547, 1.5e-2 | 0.00756 / 3.566, 1.5e-2 | 0.00757 / 3.568, 1.5e-2 |
| code1500 | scalar FP32 + float32 K/V (A) | 0.00010 / 0.078, 3.8e-4 | 0.00003 / 0.029, 8.5e-5 | 0.00002 / 0.012, 6.5e-5 |
| code1500 | ref32 itself | - | 0.00010 / 0.066, 3.8e-4 | 0.00011 / 0.076, 4.3e-4 |
| ja3100 | default | 0.01541 / 2.463, 1.9e-2 | 0.01544 / 2.459, 1.9e-2 | 0.01545 / 2.459, 1.9e-2 |
| ja3100 | A | 0.00021 / 0.401, 1.1e-3 | 0.00004 / 0.128, 3.7e-4 | 0.00003 / 0.082, 2.5e-4 |
| ja3100 | ref32 itself | - | 0.00019 / 0.273, 7.8e-4 | 0.00020 / 0.319, 9.0e-4 |
| agent4200 | default | 0.01721 / 2.880, 2.1e-2 | 0.01690 / 2.872, 2.1e-2 | 0.01690 / 2.872, 2.1e-2 |
| agent4200 | A | 0.00078 / 0.297, 1.1e-3 | 0.00008 / 0.029, 1.1e-4 | 0.00008 / 0.039, 1.2e-4 |
| agent4200 | ref32 itself | - | 0.00080 / 0.325, 1.1e-3 | 0.00080 / 0.315, 1.1e-3 |
| doc8700 | default | 0.00874 / 2.845, 1.4e-2 | 0.00874 / 2.842, 1.4e-2 | 0.00874 / 2.842, 1.4e-2 |
| doc8700 | A | 0.00034 / 0.203, 8.4e-4 | 0.00005 / 0.025, 1.1e-4 | 0.00006 / 0.030, 1.4e-4 |
| doc8700 | ref32 itself | - | 0.00033 / 0.222, 8.7e-4 | 0.00033 / 0.231, 8.9e-4 |

Reading (ESTABLISHED, six prompts): the old reference is 4 to 10 times further from f64 than the engine's own
scalar arm; ref32a is within 5e-5..1.3e-4 (hidden) of f64 on every prompt. The default's numbers do not move with
the reference (its error is 20 to 200 times larger than the reference's). What moves is every statement about the
*small* errors: part I's "fix: max 0.325 on agent4200" was the reference's error, not the arm's (0.023 against
f64). gen615 and long2675 rows are in the file (all references agree there to 1e-4).

## 9. The cost of precision, component by component

Five components were made high-precision independently. "Alone" = that component only, everything else default.

**RoPE (EMULATED, code1500, all else float32-exact, against f64):** float32 angle 4.4e-4 (worst position
1.4e-2); float64 angle, float32 rotation 7.8e-5 (3.1e-3); angle *and* rotation in float64 on the float32 inputs
6.1e-5 (2.6e-3). The angle is the whole effect; the rotation in float64 buys 1.3x, at the float32 noise level.
The engine's `k_qk_prep` has always done both in float64 (one `sincos` per pair): cost zero, nothing to gain.

**Linears, K, V, attention arithmetic (MEASURED, slots 815 / 840; hidden relative L2 over all positions; in
brackets positions above 3e-3):**

| arm (component raised) | long2675 (2,675) vs ref32a | switch |
|---|---|---|
| default | 5.7e-3 (321) | - |
| attention arithmetic alone: Tensor-Core kernel, q as two float16 terms, float16 K/V | 6.3e-3 (325) | `HOUSHO_MUSE_ATTN=tc` |
| K alone (second float16 term) | 4.1e-3 (210) | `HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k` |
| V alone | 7.6e-3 (346) | `..._TERMS=v` |
| K + V | 4.8e-3 (189) | `HOUSHO_MUSE_KV_LO=all` |
| linears alone (activations as two float16 terms) | 5.8e-3 (248) | `HOUSHO_MUSE_TC_SPLIT=all` |
| linears + K | 1.7e-3 (70) | |
| linears + V | 4.9e-3 (200) | |
| linears + K + V | 3.1e-5 (0) | the high-precision arm (section 12) |
| scalar FP32 linears + float32 K/V (reference arm A) | 2.0e-5 (0) | |

Reading: **no single component improves the result** (4.1e-3 .. 7.6e-3 against 5.7e-3: all within the scatter of
a heavy-tailed sum). Read from the pairs, the three sources left alone are: linears 4.8e-3, K 4.9e-3, V 1.7e-3
(root sum of squares 7.1e-3 against the default's 5.7e-3). The attention arithmetic is not a source. Precision
has to be bought in the products, in K and in V together; the order of importance is linears = K > V.

The same arms on two more prompts (MEASURED, slot 840; hidden against f64):

| arm | code1500 (1,499) | agent4200 (4,199) |
|---|---|---|
| default | 1.55e-2 (176) | 2.06e-2 (1,629) |
| attention arithmetic alone | 1.63e-2 (158) | 1.69e-2 (1,653) |
| K alone | 1.16e-2 (68) | 1.73e-2 (1,282) |
| V alone | 1.57e-2 (149) | 2.07e-2 (1,734) |
| K + V | 1.01e-2 (74) | 1.33e-2 (1,285) |
| linears alone | 9.1e-3 (96) | 1.38e-2 (1,430) |
| linears + K | 3.5e-3 (37) | 6.0e-3 (557) |
| linears + V | 1.10e-2 (114) | 1.26e-2 (1,351) |
| linears + K + V | 2.6e-4 (2) | 1.2e-4 (0) |

ESTABLISHED on three prompts: one component alone leaves 55..100 % of the default's error; two leave 17..80 %;
only all three reach the 1e-4 level. Left alone (read from the pairs): linears 1.0e-2 / 1.3e-2, K 1.1e-2 / 1.3e-2,
V 3.5e-3 / 6.0e-3.

**Product classes and layer kinds (MEASURED, code1500, slot 821; the full arm minus one part, hidden against
f64; full arm 2.6e-4, default 1.55e-2):** feed-forward products left at float16 5.4e-3; attention-side products
(q, k, v, gate, o) left 6.7e-3; everything but q, k, v left 1.0e-2; products of the global layers left 6.2e-3, of
the sliding layers 9.2e-3; K/V low planes missing in the global layers 6.4e-3, in the sliding layers 1.1e-2.
**No class and no layer kind can be left out**; global and sliding layers both matter (39 sliding layers carry
more than 13 global ones, per layer they are alike).

**What each component costs (MEASURED, slot 816, section 12 has the table):** linears: one more Tensor-Core
product of the same size. In the joined form that is the cost of a step with 2T rows: +11 % of the linears' time
at 1 row, +53 % at 8, +22 % at 32, +82 % at 64, +101 % for a 1,024-row chunk; workspace about 1.1 GiB
(ARITHMETIC). K and V: a second float16 plane each (2x the K/V bytes of the layer; K alone would be 1.5x, not
built) and the Tensor-Core attention kernel: +1.4 ms at 1 row, *faster* than the default kernel from 8 rows up.
RoPE: nothing. Attention arithmetic: nothing to buy.

## 10. Per-layer mixed precision

**Leave one group of four layers out (MEASURED, slots 820 / 822 / 840):** the full arm with layers 4g..4g+3 left
at the default precision (products and K/V), and the same for the products alone and for the K/V format alone
(the group's K/V as int16 + scale, section 11). Hidden against f64, all positions:

| group left out (layers) | code1500: all | agent4200: all | code1500: products only | code1500: K/V only (int16 in the group) |
|---|---|---|---|---|
| none (full arm) | 2.6e-4 | 1.2e-4 | 2.6e-4 | 2.6e-4 |
| 0 (0-3) | 9.0e-3 | 9.9e-3 | 3.8e-3 | 2.1e-3 |
| 1 (4-7) | 7.6e-3 | 1.17e-2 | 3.6e-3 | 1.0e-3 |
| 2 (8-11) | 7.0e-3 | 1.02e-2 | 8.5e-3 | 8.7e-4 |
| 3 (12-15) | 5.9e-3 | 1.20e-2 | 5.8e-3 | 3.7e-4 |
| 4 (16-19) | 5.7e-3 | 1.66e-2 | 5.1e-3 | 2.0e-3 |
| 5 (20-23) | 1.6e-3 | 2.3e-3 | 6.1e-4 | 3.1e-4 |
| 6 (24-27) | 6.9e-4 | 1.2e-3 | 5.5e-4 | 2.0e-4 |
| 7 (28-31) | 5.1e-4 | 5.8e-4 | 4.4e-4 | 2.7e-4 |
| 8..12 (32-51) | 3.1e-4 .. 3.7e-4 | 1.9e-4 .. 3.1e-4 | 3.0e-4 .. 3.4e-4 | 2.6e-4 |
| default (all groups) | 1.55e-2 | 2.06e-2 | | |

ESTABLISHED on two independent prompts (the search prompts; the held-out prompts are in section 13): **the
sensitivity is a step at layer 20.** Each of the five groups below it, left alone at default precision, brings
back 37..80 % of the default's error; groups 5..7 a few percent; layers >= 32 nothing measurable. There is no
small set of sensitive layers: there is a block of 20 (to 28) layers, all of which are needed, sliding and global
alike (section 9). Part I's amplification measurement (gain up to 200 between layers ~19 and ~46) explains the
shape: an error injected below layer 20 crosses the whole amplifying range, one injected above it does not.

**Depth sweep (MEASURED, slot 840): products split and K/V as two planes in layers 0..n-1 only:**

| n | code1500 | agent4200 |
|---|---|---|
| 16 | 5.8e-3 | 1.73e-2 |
| 20 | 1.4e-3 | 2.4e-3 |
| 24 | 8.4e-4 | 1.4e-3 |
| 28 | 6.7e-4 | 7.2e-4 |
| 32 | 5.1e-4 | 4.9e-4 |
| 52 (full arm) | 2.6e-4 | 1.2e-4 |

The depth sweep passes the hidden *total* from n = 20 on, but its worst positions do not (section 13 has the logit
metrics): what is left at n = 24 is a few dozen sensitive positions, the tail of part I.

## 11. K and V as separate knobs

Storage precision and attention arithmetic are separate switches (`HOUSHO_MUSE_KV_LO`, `HOUSHO_MUSE_KV_I16` /
`HOUSHO_MUSE_ATTN`). "32" below is two float16 planes; with split products it is bit-identical to float32 rows
(slot 813). `HOUSHO_MUSE_KV_LO_TERMS=k|v` (study switch) zeroes the other low term. MEASURED, hidden against f64:

| products | K / V | code1500 | agent4200 | long2675 (vs ref32a) | K/V bytes |
|---|---|---|---|---|---|
| default | 16 / 16 (the default) | 1.55e-2 | 2.06e-2 | 5.7e-3 | 1x |
| default | 32 / 16 | 1.16e-2 | 1.73e-2 | 4.1e-3 | 1.5x (as built 2x) |
| default | 16 / 32 | 1.57e-2 | 2.07e-2 | 7.6e-3 | 1.5x (as built 2x) |
| default | 32 / 32 | 1.01e-2 | 1.33e-2 | 4.8e-3 | 2x |
| split | 16 / 16 | 9.1e-3 | 1.38e-2 | 5.8e-3 | 1x |
| split | 32 / 16 | 3.5e-3 | 6.0e-3 | 1.7e-3 | 1.5x (as built 2x) |
| split | 16 / 32 | 1.10e-2 | 1.26e-2 | 4.9e-3 | 1.5x (as built 2x) |
| split | 32 / 32 | 2.6e-4 | 1.2e-4 | 3.1e-5 | 2x |
| split | int16 + scale, both | 3.3e-3 | 1.9e-3 | 6.7e-4 | 1.008x |
| default | int16 + scale, both | 1.13e-2 | 1.54e-2 | 3.9e-3 | 1.008x |

* K is worth about as much as all the linears, V about a third of that; **V cannot be dropped**: K32 / V16 with
  split products fails the hidden limit on two of three prompts and has 37 / 557 / 70 positions above it.
* **A new representation at the default's size: `HOUSHO_MUSE_KV_I16=<layers>`** (default off). A row is 128
  int16 values and one float16 scale per (position, K/V head); the scales live in the page pool's index plane
  (4 values per position: +0.8 % bytes). Written by `k_qk_prep` (scale = max |x| / 32767 rounded up to float16),
  read by the Tensor-Core attention kernel as `n * scale` in float32 and split into two float16 terms there.
  Quantisation error of real rows (MEASURED on dumped layer-51 rows, relative L2): K 2.5e-5, V 4.4e-5, against
  float16's 2.1e-4 for both; scales per 16 channels would give 1.8e-5 / 2.3e-5 for +6 % bytes (not built).
  K rows are flat (max / rms 3.0..6.7), V rows a little less (4.1..8.4), which is why a fixed-point row beats a
  floating-point one here: float16 spends 5 bits on an exponent these rows do not use.
  MEASURED (slot 824): default bits unchanged; ring on = ring off; prefill = one token per step on 626 / 626
  positions; a second process gives the same bits. End to end it removes 80..90 % of the K/V part of the error
  at no memory cost, but it is not float32: with split products 18 / 119 / 15 positions stay above 3e-3.
* BF16 was not run. ARITHMETIC: 8 significand bits against float16's 11 at the same 2 bytes: strictly worse here.
* Residual-correction forms: two float16 planes *is* the residual form (hi + residual). A residual of fewer bits
  (int8 residual per element: 1.5x bytes, error about 2^-19 relative) is HYPOTHESIS, not built; it would sit
  between int16 (1.008x) and two planes (2x).
* Mixtures per layer are possible (the two switches take layer lists; a layer has one format): section 13.

## 12. The high-precision arm in a form the engine's machinery accepts

Part I's fix arm stored float32 K/V rows in a pool of twice the row width: one pool, **no ring**, so a sequence
held all 52 layers for its whole length (16 sequences x 48K = 81.8 GB: more than the card). That defect is removed:

* **`HOUSHO_MUSE_KV_LO=<layers>`** (default off): the K/V rows of the named layers are two float16 terms, hi in
  the layer's plane and `lo = float16(x - hi)` in a second plane *of the same page pool*. Pages, page tables,
  forks, copy on write, trims, eviction, the host tier and the ring work on pages and are untouched; a page just
  has more planes (the engine's `kv_bytes_per_position` counts them, so `HOUSHO_NATIVE_KV_GIB` stays a byte
  budget). The attention of those layers is the Tensor-Core kernel with both terms in its products.
* **`HOUSHO_MUSE_TC_SPLIT_FORM=joined`** (default `two`): the low terms of the activations are T more "tokens" of
  the same launch, so a matrix is read and its codes converted once for both terms.

MEASURED identities (all 202,048 logits of every position compared):

| check | result | slot |
|---|---|---|
| default, new binaries, long2675 | bit-identical to the muse-spa default dump | 813, 824 |
| two planes + split products vs the float32-row arm of part I | bit-identical (2,675 positions) | 813 |
| joined form vs two launches | bit-identical | 815, 818 |
| ring on vs ring off; parallel vs serial kernel form | bit-identical | 813 |
| full depth: 64-row / 333-row chunks / token by token vs 1,024-row chunks (short, chat957, long2675) | bit-identical in every case | 818 |
| full depth: a sequence beside two others; one of 8 sequences per step | bit-identical in every case | 818 |
| full depth: fork + copy on write, eviction to the host tier and back | 16 + 16 steps bit-identical | 818 |
| prefill vs one token per step, long2675 positions 2,049..2,674 (the window slides) | 626 / 626 | 818 |
| 4-layer model: ring vs non-ring in mixed chunkings | 7,270 / 7,270 | 814 |
| 4-layer model: fork / snapshot / eviction matrix, ring on and off | 21,120 positions each, 0 different, no page leaked | 814 |
| 4-layer model: random stress, 800 operations against a shadow model | 808 positions verified, 0 different | 814 |
| scheduler: single flight of a shared prefix, creator cancelled / released / paused, nested prefixes | `prefix_wait_test` ALL PASS (16 contexts) | 819 |
| scheduler (`trace_replay`, fixed policy): 4 agent sessions x 6 turns, 3,503 steps, ring off vs ring on | every session IDENTICAL, 24 / 24 turns, 0 errors; 43.6 / 41.9 generated tok/s at 83 C; peak `memory.used` 40.8 GiB (ring off) / 26.3 GiB (ring on) with a 24 GiB pool budget | 828 (the first attempt, slot 819, hit its 170 s timeout at 27 of 32 turns: not a result) |

Capacity (MEASURED, slot 819; 61.57 GiB pool, private sequences): 165 / 61 / 43 sequences of 8,192 / 32,768 /
49,152 positions (default, muse-kv slot 66c: 336 / 124 at 8K / 32K). 16 sequences x 48K fit 2.7 times over.
Bytes per sequence 381.7 MB / 1,036 MB / 1,472 MB: exactly twice the default's.

Speed (MEASURED, slot 816, GPU at 66-70 C, 1,410 MHz, 2,048 prefix, 32 steps per cell, ms per whole step):

| arm | 1 row | 8 | 32 | 64 | 1,024-row chunk |
|---|---|---|---|---|---|
| default (repeat at the end) | 27.7 | 30.9 | 58.9 | 71.0 | 764 |
| part I fix arm (float32 rows; slot 812) | 67.2 | 70.5 | 108.7 | 133.2 | 1,368 |
| two planes + split, two launches | 44.3 | 48.1 | 91.0 | 112.4 | 1,177 |
| two planes + split, joined | 31.8 (1.15x) | 40.7 (1.32x) | 64.0 (1.09x) | 103.6 (1.46x) | 1,160 (1.52x) |

Where the time is (same slot, ms): linears 16.1 / 24.6 / 41.3 / 72.5 / 863 against the default's 14.5 / 16.0 /
33.7 / 39.8 / 429: the joined form costs what a step of 2T rows costs, almost nothing for 1 row and the full 2x
for a prompt chunk, which is bound by the number of Tensor-Core products. Attention with two planes 6.0 / 5.8 /
10.5 / 16.1 / 226 against 4.6 / 6.2 / 15.4 / 20.0 / 286 for the default `fast` kernel: the Tensor-Core kernel with
two K/V terms is *faster* than the default kernel from 8 rows up. (The default could use that kernel too; this
study does not change the default.)
