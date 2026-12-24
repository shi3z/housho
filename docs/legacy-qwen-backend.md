# Legacy backend: Qwen3.8 Flash Next (Qwen hybrid, architecture `qwen4exp`)

Until 2026-12-25 this model was the only model HOUSHO ran, and this text was the project's README. Since then the
default model is Muse Glimmer 1.5 30B ([README](../README.md), [record of the switch](default-model-switch.md)).
Nothing of the old backend was removed: it is the second `GpuModel` implementation (`QwenGpu`), selected
automatically when the model file's `general.architecture` is `qwen4exp`.

* **Frozen** at tag `qwen-freeze-20261224`: bug fixes only; its measurements below are not repeated.
* **Model**: Qwen3.8 Flash Next, GGUF UD-IQ4_XS (three files, `Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf`
  and its parts), unmodified weights. 48 layers, 512 experts, 36 recurrent delta-net layers, 12 block-sparse
  attention layers.
* **Selecting it** (no code change, no rebuild):

  ```
  ./build-native/housho-serve --model ~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf --seqs 48
  HOUSHO_MODEL=~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf ./build-native/housho-serve --seqs 48
  scripts/run_terminal_bench.sh ~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf pilot D 8 1
  ```

  With this file the runtime behaves as before the switch: ChatML chat format, greedy decoding unless a request
  sets a temperature, reasoning setting `low`, context budget 12,000 tokens, 32,768 positions per sequence, thinking
  budgets (`think_budget` and the modes built on it) active. Its CPU golden test
  (`agent_prompt_golden <qwen gguf> tests/data/agent_prompts_chatml.golden`) is byte-identical after the switch.
* **Regression checks kept for every change to shared code**: bit identity (`scripts/gpu_slot/int/3q1_*`: tokens hash
  `663b014ac1196298`, logits hash `fb06326a9d1b8416`) and engine identity (`3q2_*`: 32 agent-turns); last passed on
  `muse-int` at `5ad0dc8` (logs in `results/muse-int/slot_logs/`), not repeated on the merged `main`.
* **Where its material is**: results `results/native_cuda/`, `results/official_benchmarks/` (summaries only),
  `results/moe_routing/`, `results/swe_history/`; documents: [native-cuda-engine.md](native-cuda-engine.md),
  [native-memory-and-agents.md](native-memory-and-agents.md), [native-prefill.md](native-prefill.md),
  [attention-kernels.md](attention-kernels.md), [precision-sensitivity.md](precision-sensitivity.md),
  [virtual-context-memory.md](virtual-context-memory.md), [vcm3-milestone-20261224.md](vcm3-milestone-20261224.md),
  [speed-config-20261223.md](speed-config-20261223.md), [roadmap-400.md](roadmap-400.md),
  [benchmark-methodology.md](benchmark-methodology.md), [benchmark-results.md](benchmark-results.md),
  [think-budget-protocol.md](think-budget-protocol.md), [mixed-load.md](mixed-load.md); the comparison of both
  backends is [engine-optimizations.md](engine-optimizations.md). The llama.cpp-based backend that preceded the
  native engine is [history-llamacpp-backend.md](history-llamacpp-backend.md) and [BUILD.md](BUILD.md).

Everything below is the README of 2026-12-23 for this model, moved here unchanged except for link paths. "The
model" means Qwen3.8 Flash Next throughout; none of the numbers is about Muse Glimmer.

## Status of the Qwen-hybrid backend (2026-12-23)

**No official benchmark score exists yet.** What is measured, what is only implemented, and what is missing:

| Part | State |
|---|---|
| Native CUDA engine (48 layers, 512 experts, delta-net state) | validated against the CPU reference; **416.8 generated tok/s sustained for six minutes** with 128 synthetic agents (contexts below 768 positions, greedy, GPU thermally throttled at 84 °C). 800 and 1,000 tok/s are not reached |
| GPU sampling (temperature, top-k, top-p, repetition penalty, per-agent seeds) | token sequences identical to the host path; reproducible per seed |
| Agent runtime on the native engine | regression test passes (30 checks, run 7, exit code 0 recorded separately) |
| Session server `housho-serve` + Harbor adapter | runs official Terminal-Bench 4.1 tasks end to end, graded by the official verifier |
| Terminal-Bench 4.1 | smoke run 1 (5 tasks): reward 0/5, **invalid as a measurement** (runtime defect, see below). Smoke run 2 and baseline attempt 1 (modes B and D) were **interrupted on request before any trial finished** and count as neither failure nor completion ([record](../results/official_benchmarks/terminal_bench/interrupted_20261220/README.md)). No official score exists. A development comparison on eight fixed tasks is running. |
| Virtual context (runtime-kept working memory, file pages, adaptive budget, stall detection) | implemented; effect on a benchmark not measured |
| Thinking budget (runtime closes an over-long deliberation instead of discarding the turn) | in the baseline configuration; effect not measured yet |
| Adaptive reasoning (thinking paused at checkpoints and resumed in place, or closed when it repeats itself; separate answer budget) | implemented; never run on the model |
| Thought fork (branches continue from copied attention cache and recurrent state) | implemented; never run on the model |
| Verifier-guided search (prune stalled or error-repeating branches, restart with what failed) | implemented; never run on the model |
| Experience memory (episodes and strategies distilled from them, searched by the agent, no embeddings; store frozen before evaluation) | implemented; never run on the model |
| Chunk-wise delta rule for prefill | run on the GPU: **no speed-up** (0.90x to 1.01x), outputs differ from the sequential rule within float16-state rounding; not enabled ([report](native-prefill.md)) |
| Adaptive thought fork (branch count from free capacity, distinct lines of attack, continue in the winner's state) | implemented; never run on the model |
| Lean compaction (deliberation not kept in context, low-water mark, append-only prefix) | functional check on a throw-away task passes after two fixes; the path right after a compaction has a regression test that has not been run yet; effect on real tasks not measured ([analysis](prefill-amplification.md)) |
| Useful throughput | measured for smoke run 1: mean batch 2.43, half of the tokens discarded ([analysis](useful-throughput.md)) |
| Attention kernels (register-tiled scores and weighted sum, indexer keys pooled per run) | **bitwise identical logits**; 8,192-token prompt 570 -> 817 tok/s, generation at 16 sequences 224 -> 259 tok/s; no measurable effect in the 17-agent mixed load ([report](attention-kernels.md)) |
| MoE expert groups of 16 tokens | bitwise identical logits; +4 % on an 8,192-token prompt ([report](native-prefill.md)) |
| Virtual context memory: attention pages on GPU and pinned host memory, eviction under pressure, prefetch | single context: logits bitwise identical after evict/restore at 4K to 64K; restoring 65,536 positions takes 102 ms against 112 s of prompt evaluation. Through the scheduler under memory pressure it failed on 2026-12-20 (illegal memory access with the host tier, an endless wait without it); the causes were a restore that stopped half way and prompts that deadlocked in a full pool, both fixed the same day. Now tested: randomized eviction, restore, fork and aborted transfers against an engine that never evicts (24,000 operations, logits bitwise identical, memory checker clean), and nine staged pressure cases through the scheduler in which every job finishes or ends with an explicit error. **Not shown: any effect on task success or throughput in agent runs**; on the development tasks the tier was enabled but never triggered ([report](virtual-context-memory.md), [failure and fix](vcm-memory-pressure-p0.md)) |
| Server-side ledger: per task, session and branch counters (thinking, answer, tool call, prefill by kind, discarded, thought-fork branches, probes, KV eviction and restore, GPU pass time), written every 2 s and at SIGTERM | sums equal the scheduler's totals exactly; records survive a harness deadline, an abandoned harness, SIGTERM and SIGKILL (at most one period old); same greedy output as the binary before it ([docs/token-ledger.md](token-ledger.md)) | Checked in runs of minutes with up to six sessions. Answer and tool-call tokens are a division by characters; per-session GPU time is either overlapping (measured) or an attribution |
| Pilot sweep of thinking budgets and thought forks on 8 development tasks (tuning data, one run per condition) | no condition is distinguishable: the unchanged baseline alone solved 1 of 8 and 4 of 8 in two runs; state inheritance cut prompt tokens evaluated per branch by 40 %, with no fork ending in an adopted branch ([report](sweep-pilot-comparison.md)) |
| Thought fork of AIR: why it did not help (71 branches of the pilot run) and the next design, Budgeted Thought Fork | branches overlap, are stopped at a fixed 8 to 9 turns, get no verification target, and their partial results are discarded ([analysis](thought-fork-failure-analysis.md)); BTF is implemented behind a flag and **not yet run** ([design](budgeted-thought-fork.md)) |
| Branch isolation for forks: a sandbox per branch (mount, PID, IPC and network namespace, OverlayFS root, the task container's cgroup and capabilities), no parallel fork on running state; Budgeted Thought Fork, second version | isolation: 36 of 36 checks on each of 10 images including all 8 development task images, 16 of 16 on the harness relay, no GPU needed ([branch-isolation.md](branch-isolation.md)). The fork itself ([design](budgeted-thought-fork.md)) is implemented behind options and **not yet run on the GPU**; its comparison is registered and not started ([protocol](btf-experiment-protocol.md)) |
| 17-agent mixed load test | 86 to 87 % of prompt tokens are rebuilds after compaction; halving the rebuild doubles generation (39.6 -> 85.5 tok/s); 1,024-token steps give 70.8 tok/s; bounding steps for decode latency gives 16.0 and is not adopted ([report](mixed-load.md)) |
| Development comparison A/B/C (context 12,000 / 28,000 / 60,000 + host tier; 8 tasks, 45 minutes each) | **0 of 8 solved in all three**: a runtime-efficiency measurement only. Prompt tokens recomputed after compaction 378,914 -> 254,565 -> 114,621 (67 % -> 60 % -> 40 %); generated tok/s 90.3 -> 97.7 -> 102.0; the host tier was never triggered. No effect on solving shown ([report](dev-abc-comparison.md), [what the agents did](failure-analysis.md)) |
| Dynamic thinking budget, adaptive intelligence runtime, productivity probe, experience comparison | implemented; **not yet run on the model**; protocol and stopping rules registered before any run ([protocol](think-budget-protocol.md)) |
| SWE-bench Verified, SWE-Atlas-QnA, Terminal-Bench-Science | not run |
| FrontierCode-AA, Vals Code Migration | not evaluated: tasks or tests are not public |

Method and conditions: [docs/benchmark-methodology.md](benchmark-methodology.md).
Results as they come: [docs/benchmark-results.md](benchmark-results.md).

### What the first official smoke run found

All five sessions failed for a reason that had nothing to do with the tasks: a turn's thinking ran into the
4,000-token output limit, the runtime discarded the whole turn, and the model started the same deliberation
again. 63–97 % of the generated tokens were thrown away. Like the file re-read loop found in the in-house
benchmark, this is state the model had built being dropped by the runtime. The fix keeps the thinking in the
context and lets the same turn continue
([run record](../results/official_benchmarks/terminal_bench/tb41_smoke_D_n5_k1/README.md)).

### Reproducibility

Text the runtime shows the model carries no wall-clock time, process number or device detail. Two sessions with
the same input and seed, batched together on the GPU, were identical in all 26 commands and 3,150 tokens
([record](../results/official_benchmarks/dev_smoke/repro/README.md)). Runs started minutes apart differ because the
task container's own clock is visible in tool output.

## Measurements, 2026-12-23

![Kernel switches end to end and the first run of the thinking-budget sweep](figures/measurements_1223.png)

Everything below is measured on the A100 unless a line says otherwise. None of it is an official benchmark score.

### Engine: kernel switches, end to end (pure decode)

Branch `speed`; every switch is off by default. Step time at 8,192 positions, 60 steps, against the default engine
(mean of a run before and after; the two differ by at most 0.3 %). The logits hash is the same in all 54 runs of a
batch size. Clock 1,410 MHz in every run, 57-71 °C: no thermal throttling.

| Sequences | Default, ms per step | Router fused | Group scan | Dense surplus removed + direct state update | All switches | Indexer grid in buckets of 64 | All + graph replay |
|---|---|---|---|---|---|---|---|
| 1 | 41.18 | -3.9 % | -2.1 % | -13.5 % | -19.6 % | +0.1 % | -25.1 % |
| 2 | 42.82 | -3.7 % | -1.9 % | -13.0 % | -18.7 % | -0.1 % | -24.9 % |
| 4 | 45.42 | -1.4 % | -1.8 % | -13.5 % | -16.7 % | 0.0 % | -23.3 % |
| 8 | 51.60 | 0.0 % | -1.7 % | -13.3 % | -14.9 % | +0.1 % | -23.0 % |
| 16 | 64.96 | 0.0 % | -1.2 % | -2.4 % | -3.7 % | +0.1 % | -12.5 % |
| 32 | 94.46 | 0.0 % | -0.7 % | -2.8 % | -3.7 % | +0.1 % | -13.6 % |

At 32 sequences this is 339 -> 352 tok/s with all switches and 392 tok/s with graph replay. Capturing and
instantiating the graph (1,994 nodes) takes 2.5 to 4.2 ms. The graph figure is a replay in the profiler with a
fixed set of sequences, together with a separate compute stream and the bucketed grid; its own share is not
separated, and the engine has no graph path yet. **None of the switches has been measured under agent load.**

### Recurrent state on fewer GPU buffers than agents (VCM3)

Branch `vcm2`. The delta-net state of a sequence is 58.6 MiB, so 256 agents do not fit beside the weights.

| Check | Result |
|---|---|
| State swap alone, 32 GPU buffers, 64 / 128 / 256 logical states, 3,000 swaps each | every restored state bit-identical; GPU to pinned host 3.26 ms (17.5 GiB/s), host to GPU 3.15 ms (18.2 GiB/s), swap p50 6.4 ms, max 6.7 to 10.7 ms |
| The same with a file for the states beyond 32 (600 swaps) | bit-identical; swap p50 15.6 / 33.8 / 37.3 ms, max 47 / 42 / 206 ms at 64 / 128 / 256; write 2.9 -> 1.2 GiB/s, read 6.3 GiB/s |
| In the engine and scheduler: 64 agents on 32 seats, four turns each | **failed**: 255 of 256 agent-turns bit-identical to the reference (tokens and top-8 logits), one decode ended with "no recurrent state buffer can be freed". Cause not found yet; 128 and 256 agents were not run. 179.3 tok/s against 180.4 for the reference, 221 state evictions, no prompt token evaluated again because of an eviction |

The file is kept for contexts that sleep for a long time, not for seat rotation
([model and policy](scaling-next-steps.md)); that policy is not implemented.

### Thinking budget per turn: first run on the eight development tasks

Mode D, 20,000 generated tokens per task, official verifier, one run per condition. These are the tuning tasks:
**development data, not a score**. The GPU was thermally limited for 79 to 98 % of every run.

| Condition | Solved of 8 | Thinking tokens | Tool calls | Prompt tokens evaluated again | Solved per GPU-hour | Solved per million generated tokens | Solved per kWh |
|---|---|---|---|---|---|---|---|
| T128 | 4 | 45,294 | 516 | 220,208 (48 %) | 6.47 | 31.3 | 37.7 |
| T256 | 3 | 63,306 | 460 | 256,673 (57 %) | 5.00 | 22.6 | 27.6 |
| T512 | 4 | 70,452 | 378 | 193,793 (51 %) | 6.07 | 32.1 | 36.6 |
| T1024 | 1 | 96,578 | 358 | 199,811 (55 %) | 1.74 | 7.1 | 10.5 |
| T2048 | 1 | 110,138 | 287 | 169,296 (54 %) | 1.85 | 6.9 | 11.2 |
| T3000 | 1 | 109,724 | 281 | 170,796 (56 %) | 2.15 | 6.9 | 11.3 |
| AG512 (adaptive, from 512) | 4 | 98,584 | 295 | 165,304 (58 %) | 8.08 | 29.2 | 45.3 |

One run per condition decides nothing here. The second run of every condition (same binary, tasks and options)
solved 1, 2, 2, 4, 1, 1 and 1 of 8 in the order of the table: T128, T1024 and AG512 each differ by three tasks
between their two runs. Over both runs: T128 5 of 16, T256 5, T512 6, T1024 5, T2048 2, T3000 2, AG512 5. The rule
written down before the second run (T128 and T512 each at least three ahead of T1024, T2048 and T3000) **is not
met**, so the advantage of short budgets is not reproduced and nothing goes on to unused tasks
([protocol and result](think-budget-protocol.md)). Several sessions end
at the task's official time limit before 20,000 tokens, so this is not a pure equal-token comparison.

All of the prompt tokens evaluated again come from rebuilding the context at its limit (12,000 tokens): no KV
eviction, fork or rebuild after a tool call contributed. The only prefix shared before and after a rebuild is the
system prompt (2,152 tokens), which is reused every time.

### Budgeted thought fork: gate

The five checks of the evaluation binary pass (same output, engine correctness 28 of 28, agent runtime 34 of 34,
ledger test twice in a row after its prompt was made time-independent, fork test). The registered comparison has
not started. One earlier run of the agent test gave a different output for the same input; three repeats did not
show it again, and it is **not resolved**. A first uninitialised-memory pass over the KV stress test reported
1,920,528 reads; the 100 that were printed are all the whole-page copy made at copy-on-write, which includes rows
not yet written; the rest are not classified yet.

## Native engine

The engine in `src/native` is written from scratch: own GGUF
reader, CPU reference of the model, CUDA kernels for the A100, tokenizer and chat template; no llama.cpp or GGML code
in the library or in the binaries built on it. The agent runtime (scheduler, agent control, memory, tools) now also
builds on it (`housho_rt_native`) and passes its own tests with the real model. Results of the old backend and of this engine are kept separate.

- [Memory layout, recurrent state, prefill, many agents](native-memory-and-agents.md) (2026-12-19/20):
  - IQ3_S expert matrices are read as stored (3.4375 bits/weight) inside the Tensor Core kernel, bitwise equal to
    the 4-bit expansion: engine allocation 68.27 -> **60.21 GiB**.
  - Recurrent state per sequence 112.5 -> **58.6 MiB** (float16 delta-net matrices, float32 update). Against a
    one-bit perturbation of the float32 state, float16 storage differs by 1.2-4x in KL and less than 0.4% in
    perplexity over 6,144 tokens of code, English and Japanese; retrieval and two-hop questions at 3,700 tokens
    score 60/96 with either format. bfloat16 and int8 were measured and rejected. The default is provisional until
    the software benchmark has been compared.
  - States leave the GPU for pinned host memory only when a buffer is needed; fork shares K/V pages and the state
    snapshot (fork call 23-32 us, 58.6 MiB copied at the child's first step).
  - Prompt evaluation in runs of one sequence: 25.7 -> 626 tok/s (runs of 128) and 746 tok/s (runs of 1,024),
    bitwise equal to token-by-token evaluation.
  - Generated tokens/s, prompt tokens never counted: 313 / 416 / 476 / 508 / 494 for 64 / 96 / 128 / 192 / 256
    logical agents that generate bursts and wait for tools (128 states on the GPU), and **416.8 tok/s over six
    minutes** with 128 logical agents, GPU thermally throttled at 84 C. Limits of this result: synthetic agents,
    contexts below 768 positions, greedy decoding. 800 and 1,000 tok/s are not reached.
  - Runtime scheduler on the native engine, agents forked from a 1,047-token prefix, 256 tokens each: 25.9 tok/s for
    1 agent, 252 for 16, 338 for 32, 454 for 64 (inter-token latency p50 39 / 65 / 95 / 141 ms).
- [Native CUDA engine: first whole-model version](native-cuda-engine.md): validation against the native CPU
  reference (top-1 equal at 96/96, 93/96, 93/96 positions on code, English, Japanese; batch invariance and fork
  bitwise exact), kernels, the first throughput numbers (277 tok/s sustained for 32 sequences x 4,096 tokens with
  contexts past 2,051 positions).
- [Precision sensitivity](precision-sensitivity.md): one operand at FP16/BF16/INT8, everything else FP32.
- [Engine optimisations: measured results and engineering ideas of both backends](engine-optimizations.md) (2026-12-25).
- [Native engine correctness](native-engine-correctness.md) (CPU reference against the old backend),
  [measurement files](../results/native_cuda/README.md), [expert routing of real text](../results/moe_routing/README.md).

![Native engine: memory, agents, prefill](figures/native_scaling.png)

![Stored-state precision](figures/native_state_precision.png)

![Native CUDA throughput, first version](figures/native_cuda_throughput.png)

![Precision sensitivity](figures/precision_sensitivity.png)

## Build

CUDA 12; no llama.cpp needed for the `*_native`, `native_*` and `housho-serve` targets:

```
cmake -S . -B build-native -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-native -j
./build-native/test_correctness_native <model.gguf>
./build-native/test_agent_native <model.gguf>
./build-native/native_cuda_agent_bench <model.gguf> tests/data/long_code.tokens --agents 64,128,256 --seconds 90
```

Official benchmark through Harbor (0.30.0), tasks of Terminal-Bench 4.1.0 cloned at tag `v4.1.0`:

```
scripts/run_terminal_bench.sh <model.gguf> smoke D 5 1      # subset, mode, concurrent tasks, attempts
python3 scripts/summarize_harbor_job.py results/official_benchmarks/terminal_bench/<job>
```

## Known limitations

- No official benchmark score yet; every architecture claim above marked "not measured" is exactly that.
- The in-house software benchmark (runs 1–5 in `results/swe_history`) is kept for regression tests only. Run 5 on
  the native engine passed stage 1 in every condition and nothing after it; E8 was interrupted on request.
- A context that does not fit the KV pool waits for memory; a context alone in the pool that still does not fit
  fails after one retry.
- Memory addresses shown to cooperating agents depend on thread interleaving, so multi-agent runs are not
  bit-reproducible.
- The GPU spends most of a long run in thermal throttling (84 °C, about 1,300 MHz instead of 1,410 MHz). No safety
  limit has been changed.
- One GPU: the three Terminal-Bench tasks that need a GPU of their own are not run and are counted as unsolved in
  the 66-task figure.
- Only Qwen3.8 Flash Next UD-IQ4_XS has been tested.
