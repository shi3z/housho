# Engine speed: where the time goes in the agent load, and what each measure can buy

Written 2026-12-21 from data that already exists; nothing here is a new measurement and nothing is implemented.
Work on the engine starts after the VCM v2 and BTF verification. Target: 400 generated tok/s in total, effective,
in real agent runs (not a burst, not a synthetic load).

## 1. The agent load is not the load the profile was taken on

| | Nsight profile (`results/native_cuda/mixed_profile`) | real agent run (`pilot_D_2`, 8 tasks) |
|---|---|---|
| rows per step (prompt + generated) | 150 | 10.7 |
| generating contexts per step | 15 | 4.09 |
| step time | 274 ms | 57.5 ms |
| GPU time in kernels | 92 % | not profiled |

Step time by number of generating sequences, short contexts, unthrottled (native-cuda-engine.md): 36.5 ms at 1,
40.1 at 4, 46.0 at 8, 54.3 at 16, 75.1 at 32, 105.2 at 64. That is a fixed cost of about 36 ms per step plus about
1.1 ms per row. A step has about 1,880 kernel launches whatever its size (36 ms / 1,880 = 19 µs per launch).

Applied to `pilot_D_2` (61,928 steps, 665,680 rows, 3,558 s of GPU time, 226,378 generated tokens, 63.6 tok/s):

| part | time | share |
|---|---|---|
| fixed cost of the steps (61,928 x 36.5 ms) | 2,260 s | 64 % |
| rows (remainder: 1.95 ms per row, throttled clock, small steps) | 1,298 s | 36 % |

**Two thirds of the GPU time of a real agent run is the per-step fixed cost.** In the profiled load it is about
13 % (36 of 274 ms), which is why the profile points at dense projections and expert products while the agent runs
are bound by the number of launches. The fixed cost has not been split into host launch time and GPU-side minimum
run time of 1,880 small kernels; that split decides between fusing kernels and CUDA graphs and is the first
measurement to make (a decode-only Nsight profile at 1, 4 and 16 sequences).

## 2. Kernel time in the profiled load, by component

| component | launches per step | share of kernel time | mean run |
|---|---|---|---|
| MoE expert products | 136 | 28.1 % | 512 µs |
| dense projections (`q8_dense`, `q6_dense`) | 470 | 26.3 % | 139 µs |
| attention (scores, weighted sum, softmax, prep) | 79 | 11.9 % | 373 µs |
| GDN (update, convolution, gate) | 102 | 11.2 % | 272 µs |
| MoE router, top-k, grouping, reduce, activation | 272 | 8.6 % | 79 µs |
| `k_dot` (gates, indexer projections) | 227 | 6.2 % | 68 µs |
| indexer | 34 | 5.2 % | 382 µs |
| elementwise glue (mix, combine, norm, SiLU, casts) | 557 | 2.4 % | 11 µs |

557 launches do 2.4 % of the work; 470 dense launches are about ten per layer.

## 3. What each measure can buy

Generated tok/s = generated / (steps x a + rows x b), with a the fixed cost and b the cost per row. Estimates for
the `pilot_D_2` counts; they are arithmetic on the model above, not measurements.

| measure | acts on | upper bound in the agent load | cost | order |
|---|---|---|---|---|
| Fewer launches: fuse the elementwise glue into its neighbours, one launch for the projections that share an input, batch `k_dot` (1,880 -> about 500 per step) | a | a 36 -> about 10 ms: 63.6 -> about 115 tok/s (1.8x) | medium: kernel rewrites, each checked bitwise against the current engine | 1 |
| CUDA graph for the step | host part of a | unknown until the host/GPU split of a is measured; at most what is left of a after fusing | medium to high: the step's shapes change every step (parameters must be updated in the graph), capture excludes some calls | 2, after the split is measured |
| Less prompt evaluation after compaction (already identified: 34 to 59 % of prompt rows) | rows | rows 665,680 -> about 412,000: 1.2x at today's a, 1.5x once a is small | runtime, not engine; known mechanisms | with 1 |
| More agents per GPU (steps carry more rows) | a per token | 8 -> 32 agents: about 4x fewer steps per token | none in the engine; VRAM and the VCM tiers decide | measured by the VCM matrix |
| Dense projections | b | 26 % of kernel time in large steps; headroom unknown (not compared with a tuned GEMM at these shapes) | medium | 3 |
| MoE grouped products, expert aggregation | b | 28 % of kernel time; the products already read weights at about 1.1 TB/s, i.e. memory bandwidth, so the gain is in grouping (router path 8.6 %), not in the products | high for little | 4 |
| GDN batching | b | 11 % of kernel time | medium | 4 |
| Prompt and generation in one step | a, latency | already done (chunks of 1,024 rows beside the generating rows); bounding it made things slower | – | – |
| KV eviction and restore beside compute | – | none in the agent runs so far (0 evictions); matters only above GPU capacity, measured by the VCM matrix | done on `vcm2`, unmeasured | – |

## 4. Is 400 tok/s reachable

Not by one measure. With 8 agents (4 generating per step) and 1.94 prompt rows per generated token, even a fixed
cost of zero gives 226,378 / 1,298 s = 174 tok/s; without rebuilds about 280. The bound is the cost per row times
(1 + prompt rows per generated token).

With 32 agents (16 generating per step), unthrottled b = 1.2 ms per row:

| a | prompt rows per generated token | b | generated tok/s (arithmetic) |
|---|---|---|---|
| 36 ms (today) | 1.94 | 1.2 ms | 173 |
| 10 ms | 1.94 | 1.2 ms | 240 |
| 10 ms | 0.8 (no rebuilds) | 1.2 ms | 360 |
| 10 ms | 0.8 | 0.85 ms | 465 |

So the target needs all four together: launches cut to about a quarter, rebuilds after compaction removed, the
cost per row down by about 30 %, and about 32 agents on the card. Thermal throttling (the clock falls from 1,410 to
1,100–1,350 MHz in sustained runs) takes 5 to 20 % off every line and is not counted here.

## 5. Order of work (after VCM v2 and BTF verification)

1. Decode-only Nsight profile at 1, 4, 16 sequences: host launch time against GPU run time of the fixed cost.
2. Launch reduction by fusing, each change checked for bit-identical logits; measured in a real agent run
   (pilot tasks, same configuration as the baseline) as effective generated tok/s, not only in the bench.
3. CUDA graph if step 1 shows a host share worth it.
4. Per-row cost: dense projections first.
