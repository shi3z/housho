# Precision sensitivity of Qwen3.8 Flash Next (native CPU reference)

Status: measured on CPU with the from-scratch reference engine (`src/native`), 96 tokens per text.
This is an independent experiment of the native engine. It does not involve the old llama.cpp-based
backend, and no number here is a throughput or GPU result.

## Question

A GPU engine wants Tensor Core arithmetic, which means some operands are FP16, BF16 or INT8 instead of
FP32. Earlier work ([native-engine-correctness.md](native-engine-correctness.md)) showed that 8-bit
rounding of activations is enough to make the MoE routers choose different experts. This experiment asks
which operands matter, and whether the change shows up in the model's predictions or only in the
internal bookkeeping.

## Method

- Engine: `QwenRef` (scalar, float64 accumulation, quantized weights decoded exactly). Tool:
  `tests/native_precision.cpp`. Same checkpoint and same quantized weights in every run, so the only
  thing that changes is the precision of one activation operand; weight-quantization error is constant.
- Baseline: all activations FP32.
- Variant: exactly one operand rounded to FP16, BF16 (8-bit mantissa) or INT8 (blocks of 32 values, one
  scale per block), everything else FP32. One extra row rounds every matrix-product input to INT8.
- Runs are free-running over the same token sequence (teacher-forced tokens, not teacher-forced hidden
  states), so an early difference propagates through the recurrent state and the K/V cache as it would in
  production.
- Texts: English prose, Japanese prose, C++ source (`tests/data/*.tokens`), first 96 tokens each.
  48 layers x 96 positions = 4,608 router decisions per text.
- Metrics, all relative to the FP32 run on the same text: fraction of router decisions with the identical
  set of 10 experts; mean overlap of the sets; agreement of the top-1 next token; mean KL divergence of
  the next-token distribution; perplexity of the text; relative error of the final hidden state and of
  the delta-net recurrent state at the end.

## Router margins (FP32 baseline)

The margin is the logit gap between the 10th and 11th expert, i.e. how much the router input may move
before the chosen set changes.

| text | 1st percentile | 10th percentile | median | below 1e-3 | below 1e-2 | below 1e-1 |
|---|---|---|---|---|---|---|
| English | 7.4e-4 | 5.5e-3 | 0.038 | 1.6% | 16.7% | 82.2% |
| Japanese | 5.3e-4 | 5.4e-3 | 0.036 | 1.8% | 18.8% | 85.5% |
| Code | 6.2e-4 | 5.0e-3 | 0.037 | 1.7% | 18.1% | 81.8% |

Roughly one decision in six has a margin below 1e-2 and the distribution is the same for all three
texts. With 48 routers per token there are on average eight such decisions per token.

## Results

![Precision sensitivity](figures/precision_sensitivity.png)

Range over the three texts (min - max). Perplexity is the ratio to the FP32 run.

| operand | format | identical expert sets | expert overlap | top-1 token agreement | mean KL (nats) | perplexity ratio |
|---|---|---|---|---|---|---|
| MoE router input | FP16 | 0.757 - 0.978 | 0.973 - 0.998 | 0.917 - 1.000 | 9.9e-5 - 1.1e-2 | 1.000 - 1.005 |
| MoE router input | BF16 | 0.757 - 0.850 | 0.973 - 0.984 | 0.958 - 1.000 | 1.7e-3 - 1.4e-2 | 0.974 - 1.007 |
| MoE router input | INT8 | 0.737 - 0.792 | 0.971 - 0.975 | 0.927 - 1.000 | 1.4e-3 - 1.3e-2 | 0.984 - 1.006 |
| Expert GEMM input | FP16 | 0.863 - 0.998 | 0.984 - 1.000 | 0.990 - 1.000 | 8.9e-5 - 2.0e-3 | 0.989 - 1.003 |
| Expert GEMM input | BF16 | 0.832 - 0.860 | 0.982 - 0.984 | 0.938 - 1.000 | 7.4e-4 - 8.6e-3 | 0.990 - 1.002 |
| Expert GEMM input | INT8 | 0.754 - 0.791 | 0.973 - 0.977 | 0.927 - 0.990 | 1.8e-3 - 1.3e-2 | 0.955 - 1.011 |
| RMSNorm output | FP16 | 0.770 - 0.960 | 0.975 - 0.996 | 0.927 - 1.000 | 2.0e-4 - 1.0e-2 | 0.982 - 1.000 |
| RMSNorm output | BF16 | 0.759 - 0.824 | 0.973 - 0.981 | 0.958 - 1.000 | 1.3e-3 - 1.2e-2 | 1.000 - 1.025 |
| RMSNorm output | INT8 | 0.713 - 0.750 | 0.968 - 0.971 | 0.917 - 0.990 | 2.4e-3 - 1.6e-2 | 0.969 - 1.012 |
| GDN projection input | FP16 | 0.901 - 0.945 | 0.989 - 0.994 | 0.969 - 1.000 | 5.2e-4 - 5.4e-3 | 0.991 - 1.006 |
| GDN projection input | BF16 | 0.766 - 0.854 | 0.974 - 0.983 | 0.948 - 1.000 | 6.8e-4 - 1.1e-2 | 0.972 - 0.997 |
| GDN projection input | INT8 | 0.760 - 0.795 | 0.973 - 0.977 | 0.958 - 1.000 | 1.7e-3 - 1.3e-2 | 0.974 - 0.998 |
| GDN recurrent state | FP16 | 0.828 - 0.941 | 0.980 - 0.994 | 0.979 - 1.000 | 1.1e-3 - 5.7e-3 | 0.991 - 1.001 |
| GDN recurrent state | BF16 | 0.808 - 0.845 | 0.978 - 0.983 | 0.948 - 1.000 | 8.6e-4 - 1.2e-2 | 0.965 - 1.013 |
| GDN recurrent state | INT8 | 0.714 - 0.754 | 0.968 - 0.973 | 0.927 - 1.000 | 1.9e-3 - 1.3e-2 | 0.981 - 0.996 |
| Attention K/V | FP16 | 0.971 - 0.997 | 0.997 - 1.000 | 0.990 - 1.000 | 8.6e-5 - 2.5e-4 | 0.997 - 1.002 |
| Attention K/V | BF16 | 0.848 - 0.891 | 0.983 - 0.988 | 0.948 - 1.000 | 8.1e-4 - 8.1e-3 | 0.979 - 1.002 |
| Attention K/V | INT8 | 0.778 - 0.813 | 0.975 - 0.979 | 0.958 - 1.000 | 1.3e-3 - 1.2e-2 | 0.987 - 1.001 |
| Output projection input | FP16 | 1 | 1 | 1.000 | 2.9e-8 - 1.1e-7 | 1.000 |
| Output projection input | BF16 | 1 | 1 | 1.000 | 1.9e-6 - 6.5e-6 | 1.000 |
| Output projection input | INT8 | 1 | 1 | 0.969 - 1.000 | 8.3e-5 - 3.0e-4 | 1.000 - 1.004 |
| All matrix-product inputs | INT8 | 0.709 - 0.744 | 0.967 - 0.970 | 0.927 - 0.990 | 2.1e-3 - 1.7e-2 | 0.947 - 1.005 |

Raw rows: `results/precision/sensitivity_{english,japanese,code}.jsonl`.

## Reading

1. **Expert selection is sensitive to almost any rounding upstream of a router.** Every operand that
   feeds the residual stream changes 15-29% of expert sets at BF16 or INT8, regardless of which operand it
   is. The effect is not specific to the router input: rounding the K/V cache or the recurrent state
   flips nearly as many sets as rounding the router input itself, because a difference anywhere reaches
   the next router within one layer. This matches the margin table: a sixth of the decisions sit within
   1e-2.
2. **The sets differ by a fraction of one expert.** Mean overlap stays at 0.967 or higher, i.e. on
   average at most 0.33 of the 10 experts differ. The flipped expert is the 10th/11th by score, which
   has the smallest mixing weight.
3. **Set agreement saturates and is therefore a poor quality metric.** BF16 and INT8 on a single operand
   reach nearly the same agreement as INT8 on every operand at once (0.71-0.74). Once the trajectories
   have separated, more rounding does not separate them much further.
4. **No measurable perplexity change at this sample size.** Perplexity ratios scatter on both sides of 1
   (0.947-1.025) without a consistent sign for any operand or format; with 96 tokens per text the
   experiment cannot resolve a systematic effect of a few percent or less. Mean KL to the FP32
   distribution is at most 1.7e-2 nats. This is evidence that the predictions stay close, not proof that
   quality is unchanged.
5. **FP16 is the only reduced format that sometimes keeps the trajectory.** FP16 on K/V keeps 97-99.7% of
   sets and KL at or below 2.5e-4 on all three texts. FP16 on the expert GEMM input keeps 99.8% on
   English but 86% on code, and FP16 on the router input keeps 97-98% on English and code but 76% on
   Japanese: one early flip is enough to put a run on the other branch, so single runs vary widely.
6. **Output projection input is safe to reduce.** It feeds nothing else. FP16 and BF16 change KL by less
   than 1e-5; INT8 changes the top-1 token at up to 3% of positions.

## Not measured here

- **QSA indexer and block selection.** With 96 positions every position is attended (selection starts
  above 2,051 positions), so the indexer rows are never used and the indexer variants are bit-identical
  to the baseline by construction. They are omitted from the table. This needs sequences beyond 2,051
  tokens, which at 2.2 s per token on CPU needs the GPU engine.
- Code generation accuracy and agent task quality per precision setting.
- Throughput and VRAM per precision setting (no full GPU path exists yet).
- Weight-quantization error against the original unquantized model (not available locally).
- Longer texts. 96 tokens gives a perplexity estimate with a wide error band; conclusions 4 and 5 should
  be re-checked on thousands of tokens once the GPU engine can run them.

## Consequences for the CUDA engine

- Requiring identical expert sets to an FP32 run is not a usable acceptance test for a reduced-precision
  path: it fails for any rounding anywhere. Acceptance has to be stated on outputs (KL, perplexity,
  task results) over enough tokens, with expert overlap as a diagnostic.
- A router computed in FP32 does not by itself preserve expert selection if its input was produced by
  reduced-precision operations upstream. Whether keeping the router and the residual stream in FP32
  while only the expert body uses FP16 activations is worth its cost is the next measurement; the
  expert-input FP16 row above is the closest existing data point (86-99.8% identical sets, KL at most
  2.0e-3).
- INT8 activations are the least attractive option measured: lowest agreement on every operand and the
  largest perplexity scatter.
