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

## 6. Launch inventory from the code (static count, 2026-12-21; not a measurement)

Approved targets: at most 500 launches per step, fixed cost at most 10 ms, 400 generated tok/s effective and
sustained in real agent runs. The 464 tok/s of section 4 is arithmetic, not a measurement, and its assumption that
32 agents keep 16 contexts generating is itself to be measured (the 8-agent runs had 3.6 to 4.1 of 8).

Per layer, as the code launches them now (`src/native/cuda/layer.cu`, `moe.cu`):

| stage | launches now | what they are | same-input or pure elementwise candidates |
|---|---|---|---|
| mixer (every layer) | 6–7 | RMS norm + cast (`k_mix_norm`), dense `down`, mean + cast (`k_mix_low`), dense `up`, gate + cast (`k_mix_out`), optional `k_dot` for the injection | norm and the casts are pure elementwise around two dense products |
| recurrent block (36 layers) | 9 | dense `qkv` and `zgate` on the same input, `k_dot` alpha and beta on the same input, convolution, L2 norm, state update, gate + norm + cast, dense `out` | four products of one input (two dense, two `k_dot`) -> one launch; L2 into the convolution or the update |
| attention block (12 layers) | about 16 | dense `wq`, `wk`, `wv` and `k_dot` indexer key on the same input, three `k_attn_prep`, indexer (4), scores, softmax, weighted sum (2), dense `wo` | four products of one input -> one launch; the three preps -> one |
| feed-forward (every layer) | about 15 | dense `sh_up` and `sh_gate` and `k_dot` gate input on the same input, SiLU x gate + cast, cast, router, router sum, top-k, grouping, about 3 expert products, reduce, activation, dense `sh_down`, output mix, residual combine | three products of one input -> one launch; SiLU, casts, output mix and residual combine are elementwise; router to grouping is a chain of five small kernels |

That is about 30 launches per recurrent layer and 37 per attention layer today (1,880 / 48 = 39 measured, with the
embedding and head stages). Fusing only what shares an input or is purely elementwise gives roughly 17 to 19 per
layer, about 850 to 900 per step. Reaching 500 (about 10 per layer) additionally needs the elementwise work moved
into the dense kernels themselves (norm and cast before the product, activation and residual after it, so that the
intermediate tensors are not written to global memory) and the router chain as one kernel. The first is where the
bitwise check matters most: moving an operation into another kernel keeps the arithmetic if the operation order
per element is kept, and that is the rule for these changes; where an order has to change, the error and its
effect on generated text are measured before the change is kept.

Fixed-cost breakdown to be taken with Nsight Systems on a decode-only run (1, 4, 8, 16, 32 sequences): host time
in `cudaLaunchKernel`, gaps between kernels on the GPU, run time of the kernels, synchronisation
(`cudaStreamSynchronize`, event waits, the blocking copy of the logits), memory transfers (embedding rows up,
logits down). Temperature, clock and power are recorded per run; throttled and unthrottled samples are reported
apart.

## 7. Conditions added on 2026-12-21

* The goal is 400 generated tok/s, effective, in the real agent load. 500 launches per step is a guide, not the goal.
* Priority inside the layers: the 36 recurrent (GDN) layers. Input projections of one input in one launch;
  convolution, L2 normalisation, gate and state update with as few intermediate tensors written to global memory
  as possible.
* MoE router chain (router, sum, top-k, grouping, reduce): examine one kernel.
* RMS norm inside the dense kernel: every CTA of a product would recompute the norm of its rows, registers and
  occupancy may suffer. Kept only if the fused kernel is faster in measurement than norm + product.
* Three separate measurements: CUDA graph alone, fusion alone, both.
* Nsight Compute on the main kernels (DRAM throughput, SM utilisation, occupancy, registers) beside Nsight Systems.
* The present engine stays as the baseline: every optimisation has its own switch and is off unless switched on,
  so the baseline is the same binary with all switches off and each one can be measured alone.
* No GPU experiment for this before the VCM v2 and BTF verification have finished; the evaluation queue is not
  changed.
* Reports give measured improvement (ratio to the baseline, with temperature and clock), not counts of features.

## 8. Staged targets and thermal observations (2026-12-21)

Targets, all in the real agent load: effective generation 100, then 200, then
400 tok/s; 32 or more agents running stably at once; re-prefill after
compaction at most 10 % of prefill; exact eviction and restore of KV pages and
GDN state; solved tasks per GPU-hour as the figure to maximise. First step:
measure what the 36 ms fixed cost of a decode step consists of, and decide from
that between kernel fusion and CUDA Graph. No new thinking-control algorithm
is added.

Thermal observations taken from the saved telemetry of 14 pilot runs (no new
GPU run): the only clock event reason of any size is the driver's software
thermal slowdown (`sw_thermal`); hardware slowdown counters are 0. It starts at
83-84 C, below the 85 C maximum operating temperature (hardware slowdown 89 C,
shutdown 92 C). 46-95 % of the samples of a run have the SM clock below
1410 MHz; mean clock at 84 C is 1301 MHz, lowest seen 1020 MHz. Power under
load is about 187 W against a 300 W limit, so the power cap is not the cause
(`sw_power_cap` appears in under 0.3 % of samples). The card is passively
cooled (no fan of its own) in a desktop board; chassis fan speed and inlet
temperature are not exposed to the OS without loading a sensor driver, and
were not read. No limit or safety setting was changed.

## 9. Fixed-cost breakdown brought forward (2026-12-21)

Order of the queue, changed by the user: build-btf verification, vcm2 short
tests, this breakdown, then the registered long runs (second run of plan 2,
equal-token-budget runs, fork comparison). Development happens on branch
`speed` in its own worktree and build directory; the evaluation binaries
(`build-ledger`, `build-btf`) are not rebuilt.

Host-bound dispatch is tested as a hypothesis of its own, with no kernel
changed (`scripts/fixed_cost_profile.sh`, analysis
`scripts/nsys_step_breakdown.py`):

- `QwenGpu::enqueue_seconds` / `readback_seconds`: host time of a step up to
  its last launch, and time waiting in the readback. If the first is close to
  the step time the host is the limit; if it is small the GPU is.
- Nsight Systems timeline: kernel time, copies, GPU idle time split into "the
  host had not issued the next call yet" and "issued but not started", API
  time by call.
- CUDA graph: with `HOUSHO_STREAM=1` the engine computes on a stream of its
  own (default: the legacy stream, as before); one decode step is captured and
  launched again. It repeats the same step, so it times execution control
  only and is not a generation; the logits of its first launch are compared
  (hash) with the dispatched step.

Status: compiled, not run. Thermal throttling is a separate matter from the
software work: every run records temperature, clock, power and clock event
reasons each second, and no limit is changed.

## 10. Measured: what the fixed cost of a decode step is (2026-12-21)

`results/native_cuda/fixed_cost/`, context 8,192, 60 steps per run, development
build of branch `speed`, no kernel changed. Every run stayed at 1410 MHz with
no clock event reason (47-70 C), so throttling is not in these figures.

| sequences | dispatch ms/step | host enqueue ms | graph replay ms/step | graph vs dispatch | kernel time ms | GPU idle ms | idle, host had not issued ms |
|---|---|---|---|---|---|---|---|
| 1 | 41.20 | 19.34 | 38.92 | -5.5 % | 39.77 | 2.17 | 0.05 |
| 4 | 45.47 | 21.51 | 42.38 | -6.8 % | 43.89 | 2.22 | 0.12 |
| 8 | 51.72 | 24.55 | 47.53 | -8.1 % | 50.08 | 2.27 | 0.17 |
| 16 | 65.08 | 31.13 | 59.23 | -9.0 % | 63.45 | 2.35 | 0.25 |
| 32 | 94.90 | 45.17 | 85.19 | -10.2 % | 92.98 | 2.47 | 0.37 |

Dispatch on a stream of its own gave the same times as the default stream
(within 0.5 %). The logits after the first step have the same hash in dispatch
and in the first graph launch. Kernel time and idle time are from the runs
under Nsight Systems (1,986 kernels and 9 copies of 4-136 kB per step); the
graph replay repeats one step and is a timing only.

Findings:

- The host is not the limit. The GPU is executing kernels for 95-98 % of a
  step; it waits for a call the host has not issued yet for 0.05-0.37 ms per
  step. The host finishes issuing about half way through the step and then
  waits in the readback.
- The fixed cost is kernel execution, not launches: at one sequence 39.8 ms of
  kernel time against 2.2 ms of gaps (median gap 1.1 us). The 714 kernels
  shorter than 5 us add up to 2.0 ms, the 1,053 shorter than 10 us to 4.7 ms.
  Removing launches as such can therefore recover a few ms, not 26.
- CUDA graph replay (execution control only) is worth 5.5 % at 1 sequence and
  10.2 % at 32.
- Where the 39.8 ms at one sequence are (ms; at 32 sequences in brackets):
  q8 dense projections 14.1 (22.5), IQ3 expert products 6.8 (16.8), `k_dot`
  3.1 (4.7), router chain `moe_router`+`moe_topk`+`moe_group`+`moe_router_sum`
  5.0 (6.7), attention output and scores 3.6 (7.3), other expert products 1.1
  (7.9), `k_mix_norm` 0.9 (0.9), indexer 1.7 (7.7), GDN update 0.6 (13.6).
- Per added sequence (slope from 1 to 32): 1.71 ms, of which GDN update 0.42,
  IQ3 expert products 0.32, q8 dense 0.27, other expert products 0.19,
  indexer 0.19, attention scores 0.12.

Consequences for the order of work (to be confirmed by end-to-end
measurements, each behind its own switch):

1. q8 dense at small batch (14 ms of the fixed cost, 28.5 us per launch at one
   row): why a one-row product takes that long is the first question for
   Nsight Compute (memory throughput against occupancy).
2. Router chain: 5 ms that do not depend on the batch; a single kernel is the
   candidate.
3. GDN update: the largest per-sequence cost.
4. CUDA graph: a measured 5-10 %, independent of the above; needs per-step
   arguments (positions, page tables) to become a real decode path.
5. Fusing the small elementwise kernels: bounded by about 2-5 ms per step.

## 11. Strategy revised after the breakdown (2026-12-21)

- The hypothesis that the host limits dispatch is rejected (section 10). The
  guide of 500 kernel launches per step is withdrawn; the aim is less GPU
  compute time per step.
- Targets are kept apart. Decode alone, 32 sequences: 400, then 500, then
  600 tok/s (measured now: 32 / 94.9 ms = 337 tok/s at context 8,192, not
  throttled). Real agent load: 100, then 200, then 400 tok/s effective. Besides
  the generation rate: effective rate, solved tasks per GPU-hour, re-prefill.
- Order of investigation, each with Nsight Compute first and a minimal test of
  one hypothesis before any integration: q8 dense projections (1-32
  sequences), GDN state update (state precision is not to be reduced), MoE
  expert products and router apart, CUDA graph on a real continuous decode.
- Combined effects are measured, not added up. Every optimisation has its own
  switch; comparisons are made without thermal throttling.

Read from the code, to be checked against the profiler: `q8_dense` computes
every block for 32 token slots whatever the number of tokens (slots beyond T
repeat a token and are not stored), which fits its measured time growing only
from 14.1 to 22.5 ms between 1 and 32 sequences.

## 12. Nsight Compute: not measured yet (2026-12-21)

All 24 runs of `scripts/ncu_kernels.sh` ended with `ERR_NVGPUCTRPERM`: the
driver restricts GPU performance counters to administrators
(`RmProfilingAdminOnly: 1`) and this account has no password-less sudo. Kept in
`results/native_cuda/ncu_run1_no_permission/`. Memory throughput at the L2 and
DRAM level, SM use, achieved occupancy, warp states and instruction mix are
therefore not measured.

What can be said without the counters:

| kernel | registers per thread | spill | shared memory | threads per block |
|---|---|---|---|---|
| `q8_dense` | 66 | 0 | 512 B + 512 B per warp | 256 (8 warps) |
| `moe_expert_iq3` | 56 | 0 | 4,096 B | |
| `moe_expert` | 68 | 0 | 1,024 B | |
| `k_gdn_update_run` | 34 | 0 (512 B stack) | 1,024 B | Sd |
| `moe_router` | 48 | 0 | 0 | ne |
| `moe_topk` / `moe_group` | 32 / 32 | 0 | 8,468 B / 12,288 B | ne |
| `k_dot` | 27 | 0 | 2,048 B | |

(`nvcc -Xptxas -v`, sm_80.) No kernel spills registers.

Bytes against measured time (sizes from the engine's memory table, times from
section 10; an upper bound of the rate, since a step may not read everything):

- q8 dense and `k_dot` weights are inside "other layer weights", 3.67 GiB,
  read in 17.2 ms of kernel time at one sequence: at most 213 GiB/s.
- Router weights 0.234 GiB in 2.5 ms: 94 GiB/s.
- GDN state 58.6 MiB per sequence, read and written: 3.66 GiB at 32
  sequences in 13.6 ms, 269 GiB/s.

These rates are several times below what the card's memory can deliver, so
none of the three looks limited by device memory throughput; that is an
inference from sizes and times, to be confirmed with the counters.
`q8_dense` uses `mma.sync` (m16n8k16, float16 operands) and computes 32 token
slots per block whatever the number of tokens.
