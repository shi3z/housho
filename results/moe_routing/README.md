# Expert routing of real text (native CPU reference) and the GPU expert block

Native engine only. Source: `tests/native_moe_dump` run on the first 160 tokens of the English
and code texts and all 157 of the Japanese text in `tests/data` (477 positions, 48 layers,
22,896 router decisions). `*.experts` holds the chosen experts, `*.margins` the router
margins; the layer-0 activations used by the GPU check are not committed (regenerate with
the tool).

## How many distinct experts a decode step touches

A step with T tokens (one per agent) reads the weights of every distinct expert once per
expert matrix. T positions are drawn at random from the 477 (200 draws), counted per layer.

| tokens in the step | uniform routing would give | measured mean | least concentrated layer | most concentrated layer | tokens per expert |
|---|---|---|---|---|---|
| 1 | 10.0 | 10.0 | 10.0 | 10.0 | 1.00 |
| 8 | 74.7 | 59.9 | 69.3 | 53.3 | 1.33 |
| 16 | 138.6 | 97.4 | 121.1 | 81.2 | 1.64 |
| 32 | 239.6 | 146.8 | 196.2 | 115.8 | 2.18 |
| 64 | 367.1 | 204.6 | 277.6 | 156.3 | 3.13 |
| 128 | 471.0 | 263.6 | 349.9 | 200.4 | 4.86 |

* Routing is far from uniform: the 51 most used experts of a layer (10%) take 57.5% of the
  selections on average (35-72% depending on the layer), and on average 155 of 512 experts
  of a layer were never chosen in these 477 positions.
* At 64 tokens a step touches 205 experts per layer instead of the 367 that the uniform
  benchmark in `results/native_cuda` assumes, i.e. 44% less weight traffic for the expert
  products, which are limited by memory traffic.
* Limits: three short texts. Agents working on similar code may concentrate more, a wider
  mix of tasks less. The histogram has to be re-measured on agent workloads.

## GPU expert block against the CPU reference (`../native_cuda/moe_block_layer0.txt`)

`src/native/cuda/moe.cu`: router (float64 accumulation), top-k and weights, grouping by
expert, up/gate/down expert products on Tensor Cores, weighted sum; all on the GPU, no
host readback. Layer 0, the 477 router inputs of the dump:

* router logits bitwise equal to the CPU reference at 477/477 positions;
* chosen experts and their order identical at 477/477 positions;
* block output: max relative error 4.1e-4, mean 1.4e-4 (activations rounded to float16;
  weights exact);
* batch invariance: 2,394 token results from 40 random batches (1-128 tokens, random order,
  repeats) are bitwise equal to the same token computed alone.

Time of the whole block (10 kernel launches, real routing of the texts, A100):

| tokens | distinct experts | ms per block | per-kernel (synchronized) us: router / top-k / grouping / up+gate / down |
|---|---|---|---|
| 1 | 10 | 0.224 | 57 / 31 / 24 / 98 / 21 |
| 8 | 68 | 0.354 | 58 / 32 / 31 / 166 / 73 |
| 32 | 184 | 0.704 | 62 / 32 / 51 / 381 / 180 |
| 64 | 287 | 1.075 | 96 / 32 / 78 / 581 / 288 |
| 128 | 361 | 1.572 | 143 / 53 / 131 / 829 / 407 |

(The tokens of this timing are taken from evenly spaced positions of the three texts, which
gives more distinct experts than the random draws above.) The router, top-k and grouping
kernels cost 0.11 ms at one token: they are latency-bound serial loops and the next thing
to shorten for low concurrency. The shared expert is not part of the block yet. 48 such
blocks per step would be 52 ms at 64 tokens and 75 ms at 128; this is one layer measured,
not a model throughput.
