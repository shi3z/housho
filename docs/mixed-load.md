# Prompt evaluation and generation mixed: the 17-agent load test

`tests/bench_sched_mix.cpp` puts the model-bound part of the agent load on the scheduler: 17 agents, each in a loop
of "evaluate a tool output (about 400 tokens), generate about 300 tokens", and when a context reaches 12,000
tokens it is dropped and rebuilt with 8,000 tokens (what compaction does). No tools run. Measurement starts when
every agent has finished its first turn and lasts 180 s. Raw: `results/native_cuda/sched_mix/` (`runs.txt`,
`summary.csv`, one step trace per setting). The GPU was at its thermal limit in every run (84 °C, 1,105 to
1,176 MHz of 1,410); limits were not touched.

![Generated tokens per second by setting](figures/sched_mix_generated.png)

| Setting | Generated tok/s | In completed turns | Per agent | Prompt tok/s | Rebuild share of prompt tokens | Step with decoders p50 / p95 / p99 (ms) | VRAM (MiB) | GPU |
|---|---|---|---|---|---|---|---|---|
| before_v1_kernels (first attention kernels) | 43.0 | 68.8 | 2.53 | 352 | 86 % | 494 / 662 / 680 | 70,749 | 84 °C, 1,105 MHz |
| base (tiled attention kernels) | 39.6 | 64.0 | 2.33 | 344 | 87 % | 538 / 694 / 713 | 70,749 | 84 °C, 1,129 MHz |
| decode_first150 (step bounded to 150 ms) | 16.0 | 45.9 | 0.94 | 275 | 91 % | 150 / 159 / 162 | 70,749 | 84 °C, 1,174 MHz |
| shortest_first | 41.7 | 75.7 | 2.45 | 332 | 86 % | 486 / 699 / 719 | 70,749 | 84 °C, 1,144 MHz |
| chunk1024 (no effect: the engine's step limit was 256) | 39.6 | 64.0 | 2.33 | 345 | 87 % | 536 / 688 / 707 | 70,749 | 84 °C, 1,123 MHz |
| chunk64 | 33.8 | 57.6 | 1.99 | 278 | 93 % | 229 / 242 / 263 | 70,749 | 84 °C, 1,108 MHz |
| lean4000 (rebuild to 4,000 instead of 8,000) | 85.5 | 121.2 | 5.03 | 234 | 54 % | 93 / 676 / 704 | 70,749 | 84 °C, 1,153 MHz |
| moe16 (expert groups of 16) | 41.1 | 66.7 | 2.42 | 351 | 87 % | 521 / 674 / 688 | 70,749 | 84 °C, 1,128 MHz |
| batch1024 (1,024 tokens per step) | 70.8 | 97.8 | 4.16 | 449 | 86 % | 82 / 1,524 / 1,614 | 71,933 | 84 °C, 1,176 MHz |
| batch1024_shortest | 66.7 | 102.6 | 3.93 | 456 | 86 % | 82 / 1,574 / 1,627 | 71,933 | 84 °C, 1,165 MHz |

"Generated tok/s" is the scheduler's counter over the window; "in completed turns" counts whole turns that ended
in the window (it includes tokens generated before the window began, so it is an upper reading); "per agent" is
the first divided by 17.

## What the numbers say

* **86 to 87 % of the prompt tokens are rebuilds**: contexts evaluated again after compaction. New input (tool
  output) is the small remainder. In operating-system terms the load is thrashing.
* **Halving the rebuild doubles generation** (39.6 -> 85.5 tok/s). This is the lever.
* **Throttling prompt evaluation to protect decode latency makes everything slower** (16.0 tok/s): contexts then
  wait for their prompts and only 2.4 of 17 are generating in a step. Not adopted.
* **A larger step helps** (70.8 tok/s with up to 1,024 tokens per step against 39.6 with 256): prompt rows are
  cheaper in large steps. The price is latency for the contexts that are generating: 1.5 s steps at p95.
* Shortest-prompt-first changes little; expert groups of 16 change little in this load.
* The tiled attention kernels, 43 % faster for a single 8,192-token prompt, **do not show here** (39.6 against
  43.0 tok/s, within the run-to-run spread seen between `base` and `chunk1024`, which are the same configuration).
  See the profile below: attention is about 15 % of this load.

## Profile of the mixed load (Nsight Systems, 44 s, 163 steps)

`results/native_cuda/mixed_profile/`. 306,000 kernel launches, about 1,880 per step; kernel time 40.4 s of 44 s.

| Part | Share of kernel time |
|---|---|
| Dense projections (`q8_dense`, 469 launches per step) | 25.9 % |
| MoE expert products | 27.7 % |
| MoE router, top-k, grouping | 7.9 % |
| Delta-net update | 9.9 % |
| Attention scores | 9.1 % |
| Indexer (pooling, scores, selection) | 5.1 % |
| Attention weighted sum | 2.2 % |
| `k_dot` (indexer and gate projections) | 6.2 % |
| Other | 6.0 % |

Why a prompt row costs more here than in a single 1,024-token prompt (about 2.2 ms against 1.2 ms):

* the clock: 1,105 to 1,176 MHz against 1,410 when the single-prompt figures were taken (about 1.25x);
* the step limit of 256 tokens: the per-step fixed cost and the 1,880 launches are spread over a quarter of the
  rows, and MoE grouping shares less (27.7 + 7.9 % here against 20 % in a 1,024-token step);
* no single kernel dominates. Host-device copies are negligible (95 MB in 44 s).

One run did not give a measurement and is kept in `results/native_cuda/sched_mix/failed_runs.md`: 17 contexts of
20,000 tokens against a positional pool of 8 GiB waited for memory indefinitely. With the host tier
([virtual-context-memory.md](virtual-context-memory.md)) memory pressure moves contexts out instead.

Not measured yet: the same load with long contexts kept (no rebuilds) and with the host tier under 32 to 128
agents.
