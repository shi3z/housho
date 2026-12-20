# Virtual context memory under memory pressure: the failure, its causes and the fix (P0)

On 2026-12-20 the memory-pressure test through the scheduler (`tests/test_kv_pressure.cpp`) failed in both
configurations: with the host tier the engine aborted with `an illegal memory access was encountered`; without it
no job ever ended. This document records what was wrong, what was changed, and what was run to establish that
the memory management is correct. The registered thinking-budget comparison was held until all of it passed.

Raw outputs: `results/native_cuda/kv_tier/p0/` (each test with its `.txt` and `.exit`), the failed runs in
`results/native_cuda/kv_tier/pressure_*` and `pressure_failed_20261220.md`.

## 1. Causes

### 1.1 A restore that stopped half way (the illegal memory access)

`KvManager::restore(slot)` marked the sequence resident first and then allocated a GPU page for each of its
pages. When the pool ran out in the middle, it threw `kv pool: out of pages` and left the sequence in a state that
must not exist: "resident", with some pages on the GPU and the rest not, a page table that still held the numbers
of GPU pages given to other sequences long ago, and per-page user counts that were wrong from then on.

This happens exactly when the scheduler prefetches a context for a new job (`Engine::prefetch`, called when a job
arrives for a context that already has history) while every resident context took part in the last step, so that
nothing may be evicted for it. `Engine::prefetch` caught the exception and went on ("no room now"). The next step
of that context read and wrote through the stale page table, and a fork of it wrote page number -1 into the
table of the copy.

That is the second turn of six contexts in a pool for three: all six get a job at once, all are prefetched, the
pool cannot hold them. The first turn passed because empty contexts are not prefetched.

Evidence:

* With `CUDA_LAUNCH_BLOCKING=1` and the exception text preserved, the failed run reports
  `decode failed: moe_forward: an illegal memory access was encountered`, then `page table: ...` for every later
  step, starting with the second turn (`pressure_host_tier_run2_blocking.txt`).
* `tests/native_kv_partial_restore.cpp` constructs the situation deterministically with the engine alone (six
  contexts, a pool of 27 pages, four contexts in one step, then a prefetch that needs six pages with three free).
  Built against the engine of commit `5ca3821` it prints `prefetch threw: kv pool: out of pages` and dies with a
  segmentation fault at the next use (`partial_restore_before_fix.txt`, exit 139). On the fixed engine the
  prefetch returns without changing anything, the bookkeeping checks pass, and 17 steps match an engine that
  never evicts, bitwise (`partial_restore_after_fix.txt`).

The earlier randomized stress run did not find it because it stepped at most three of eight slots at a time, so
a victim was always available. Single-context checks (`check_*.txt`) cannot reach it at all.

### 1.2 Prompts that deadlocked, and a context that retried for ever (no host tier)

Without the host tier nothing can make room once the pool is full. The scheduler gave every waiting prompt an
equal share of each step, so six prompts of 3,000 tokens in a pool for three were each evaluated half way; then
the pool was full and none could finish. The rule for that case set the largest context aside and let it back
"when the pool has grown". A context that failed while it was the only one in the step was set aside with a
marker value (-2) that made the comparison true at once, so it came back on the next step, failed, and was set
aside again: 105,065,424 times in 240 seconds (`pressure_no_host_tier_run2.txt`). Because it counted as active,
the rule that ends a hopeless wait ("nobody is left to free memory") never applied.

### 1.3 Defects found by reading and by the new invariants (not shown to have caused a failure)

* **Pages left behind on the GPU.** When the last resident user of a page went away through `release` or a copy
  on write while a sequence on the host still referred to it, the page stayed on the GPU. No eviction looked at
  it (victims are resident sequences), but the room estimate counted it as reclaimable.
* **Room for a step was an estimate.** The engine wrapper admitted a step with "new pages + 2 per run <= room".
  An allocation could still fail inside the step, after part of it had been appended.
* **No atomicity in prefetch.** Besides 1.1: a prefetch could evict other contexts to make room, including ones
  about to run.

## 2. Changes

### 2.1 Page states (`include/housho/native/cuda/kv.h`, `src/native/cuda/kv.cu`)

Every page is in one of four states, derived from its bookkeeping (`KvManager::state`):

```
GPU_RESIDENT --evict, no host copy--> EVICTING --copy to host completed--> HOST_RESIDENT
GPU_RESIDENT --evict, valid host copy-------------------------------------> HOST_RESIDENT
HOST_RESIDENT or EVICTING --restore--> RESTORING --awaited by the compute stream--> GPU_RESIDENT
```

Rules, each enforced by ownership and CUDA events, without a global synchronization:

* **A page in transfer is not freed or reused.** A GPU page that leaves goes to a pending list with the event
  that ends its last use: the copy to the host on the transfer stream (EVICTING), everything enqueued on the
  compute stream so far (a page with a valid host copy, or a released page), or the transfer stream's position
  after a copy that may still be writing it (a RESTORING page that is evicted or released). It returns to the
  free list only when that event has completed (`reap`).
* **A page in transfer is not used by a step.** A step calls `use(slot)` for each of its sequences before any
  kernel is launched; that makes the compute stream wait for the event of the newest restore the sequence needs
  (`cudaStreamWaitEvent`), which turns RESTORING into GPU_RESIDENT. `append` refuses to write or copy from a page
  that is not GPU_RESIDENT.
* **Transfers are ordered by the streams.** A copy to the host waits for a compute event recorded after the
  kernels that wrote the page; a copy to the GPU waits for a compute event recorded after the kernels that may
  still read the GPU page's previous content; copies of one page run in order on the one transfer stream, so a
  restore enqueued behind an unfinished eviction reads a complete host page.
* **Restore is all or nothing.** It counts first. A prefetch uses free pages only and never evicts; without room
  for every page it changes nothing. A step's restore may evict sequences outside the step.
* **A step is admitted exactly.** `step_fits(slots, new positions)` counts the pages the step needs (pages of its
  sequences that are not on the GPU, new pages, a private copy of a shared last page) against free pages, pages
  being freed, and what evicting every other sequence would free (limited by host room). `decode()` refuses a step
  that does not fit before changing anything; the step's sequences are declared first (`begin_step(slots)`) and
  cannot be chosen as victims while the step is prepared.
* **No page is left behind.** A page whose last resident user goes away is moved out at that moment
  (`drop_user`). If the host is full it stays as a counted orphan that allocation pressure moves out later.

`KvManager::check()` verifies the bookkeeping: every GPU page is free, pending, or owned by exactly one handle;
reference and user counts equal what the page tables say; resident sequences have all pages on the GPU or on the
way there; host pages are unique; no orphan exists while the host has room. `HOUSHO_KV_CHECK=1` runs it after
every engine operation of the runtime (decode, prefetch, fork, release).

### 2.2 Scheduler (`src/scheduler/scheduler.cpp`)

* **Memory commitment for prompts.** A prompt takes part in a step only if the pool can hold all that is left of
  it, plus a little generation (`SchedConfig::kv_commit_gen`, 256 positions), together with the contexts already
  in the step and the prompts ahead of it; prompts that have started are counted first. A prompt that does not
  fit is held back whole (`mem_defers`, `mem_deferred` in `/v1/stats`). If nothing is running and nothing fits,
  the first prompt ends with the explicit error `KV cache is full`.
* **The endless retry is gone.** A context set aside after failing alone comes back when the pool has really
  grown, or as the last one left, and then ends with an explicit error if it still does not fit.
* The whole of `max_tokens` is deliberately not reserved: a turn may ask for 20,000 tokens and use 500, and
  holding prompts back on that bound would slow conditions with large thinking budgets for a reason unrelated
  to them. The consequence is stated plainly: without a host tier, a pool that generation really fills ends in
  explicit errors for some jobs.
* When `mem_defers` is 0 in a run, the commitment never changed a scheduling decision in it.

### 2.3 Other

* `Engine::decode` and `Engine::prefetch` print the reason of a failure; it was dropped before.
* `tests/test_agent.cpp` case 3b expected deliberation to be dropped at least once. That is not implied by its
  task (deliberation is dropped only from turns that thought for more than 600 characters); run 8 failed on that
  expectation alone (34 passed, 1 failed). The line is now informational.

## 3. Tests

All on the real checkpoint. Engine-level tests load its first layers only (`--layers 4`: one sparse attention
layer and three recurrent layers), which keeps two engines in memory; scheduler-level tests use the full model.

### 3.1 Engine: randomized operations against an engine that never evicts (`tests/native_kv_stress.cpp`)

Two engines get the same operations: steps of one to three sequences, forks, releases; the tested one also gets
evictions and prefetches at random and, with `--abort 1`, releases right after an eviction or a prefetch was
started. After every step the logits must equal the reference bitwise; after every operation `check()` must pass.

| Run | Slots, longest context | GPU pool | Operations (steps) | Evictions (by pressure) | Restores | Released in transfer | Logit mismatches |
|---|---|---|---|---|---|---|---|
| 1 no host tier | 8, 512 | 80 pages | 3,000 (1,657) | 0 | 0 | 85 | 0 |
| 2 host tier | 8, 512 | 33 pages | 3,000 (1,646) | 351 (4) | 326 | 0 | 0 |
| 3 host tier, aborts | 8, 512 | 33 | 3,000 (1,662) | 331 (0) | 257 | 113 | 0 |
| 4 pool for two contexts | 8, 512 | 24 | 3,000 (1,602) | 454 (111) | 366 | 116 | 0 |
| 5 pool for one context | 8, 1,024 | 23 | 3,000 (1,587) | 620 (316) | 545 | 104 | 0 |
| 6 sixteen slots | 16, 512 | 24 | 3,000 (1,629) | 1,416 (1,190) | 1,285 | 121 | 0 |
| 7 long contexts | 16, 2,048 | 72 | 6,000 (3,263) | 704 (5) | 564 | 225 | 0 |

One step in run 5 was refused by `step_fits` (three contexts that cannot be on the GPU together) and not
submitted, as the scheduler does. `compute-sanitizer --tool memcheck` over 250 operations of the same test (two
layers, pool for two contexts, aborts): `ERROR SUMMARY: 0 errors` (`memcheck_stress.txt`).

### 3.2 Scheduler: staged pressure (`tests/test_kv_pressure.cpp`, pool 0.25 GiB = 9,664 positions)

Six contexts of 3,000 tokens (47 pages each) in a pool of 151 pages; `HOUSHO_KV_CHECK=1` verifies the
bookkeeping after every engine operation. A job counts as hung when it has not ended after 240 s.

| Stage | No host tier | Host tier (2 GiB pinned) |
|---|---|---|
| 1 six contexts, first turn (the set exceeds the GPU pool) | 3 finished, 3 explicit errors, 0 hung | 6 finished |
| 2 second turn for all six | 1 finished, 5 explicit errors, 0 hung | 6 finished |
| 4 four more turns for all six (repeated eviction and restore) | not applicable | 4 x 6 finished |
| 5 two forks under pressure, copy on write | | 8 finished; both children generated exactly their parent's tokens |
| 6 three contexts rebuilt as a compaction does, while others run | | 5 finished |
| 7 sessions released while their pages are moved out | | 6 finished |
| 8 jobs cancelled while their contexts come back (three rounds) | | each round: 3 finished, 3 cancelled; next turn 6 finished |
| 9 a survivor against a replay of its history with the pool to itself | | the same 64 tokens (5,556 tokens of history) |
| 3 one request that cannot fit even alone (12,000 tokens) | explicit error `KV cache is full` | explicit error `KV cache is full` |
| Exit code | 0 | 0 (also 0 without `HOUSHO_KV_CHECK`) |

With the host tier: 76 evictions (all by allocation pressure), 71 restores, 1.3 GB moved to the host and 6.8 GB
back, no job set aside (`mem_waits 0`). Before the fix the same test gave 0 finished and 6 hung without the tier
and aborted in stage 2 with it.

Without the host tier "three finished, three explicit errors" is the correct outcome: the pool holds three such
contexts, sessions keep their context after a turn, and nothing can make room. Stages 4 to 9 need the tier.

Stage 9 compares generated tokens (greedy), not logits; the bitwise logit comparison is the engine-level test.

### 3.3 Restore time (`tests/native_kv_tier_check.cpp`)

One context, evicted and restored twice, then evicted once more by allocation pressure; logits afterwards
bitwise identical to a fork taken before (all lengths: `ALL IDENTICAL`). Each length in its own process; the GPU
was at 63, 69 and 82 C at the end of the three runs (the card throttles near 84 C).

| Context | Restore before the fix | Restore after | Evict (first) before / after | Evaluating the prompt again |
|---|---|---|---|---|
| 4,096 | 9.4 ms | 9.4 ms | 102.5 / 106.7 ms | 4.9 s |
| 16,384 | 28.1 ms | 28.0 ms | 116.9 / 120.2 ms | 21.1 s |
| 65,536 | 102.3 ms | 103.1 ms | 369.9 / 397.1 ms | 104.4 s |

Restore time is unchanged. The first eviction is 3 to 7 % slower in this single measurement; it was not
repeated and the GPU temperature differed between the two sets of runs, so whether that is the change, the
temperature or run-to-run variation is not known.

### 3.4 Existing regression tests

On `build-native3`, the same source as the commit:

| Test | Result |
|---|---|
| `test_agent_native` (agent runtime on the model: tools, compaction, subagents, fork, budgets, cancel), run 9 | exit 0, 34 passed, 0 failed (`results/native_cuda/agent_runtime/test_agent_native_run9.txt`). Run 8, before the fix, had the same 34 and one failure on the wrong expectation of 2.3. |
| `test_correctness_native` (scheduler: batching, forks, cancel against solo runs) | exit 0, 27 passed |
| `native_kv_tier_check` at 4,096, 16,384 and 65,536 | all identical (3.3) |
| `test_kv_pressure`, both configurations | exit 0 (3.2) |

The binary that serves the runs from here on, `build-p0`, was built separately from the committed source and
passed `test_kv_pressure` with the host tier and bookkeeping checks (33 checks) and `native_kv_partial_restore`
(`pressure_host_tier_build_p0.txt`).

## 4. Binaries and what may be compared

| Build | Source | Served |
|---|---|---|
| `build-native` (2026-12-20 15:18) | `e438a82` | development comparison A/B/C |
| `build-native2` (17:00) | `3402618` | regression run 8, the failed pressure tests. Registered for the thinking-budget sweep, but no sweep job ran on it. |
| `build-native3` (rebuilt during this work) | working tree, equal to `71d70fc` for the tests of sections 3.2 to 3.4 | the tests of this document |
| `build-p0` (19:06) | `71d70fc` (the fix; later commits change documents and results only) | the pilot baseline `dev_ladder/pilot_D_1` and `dev_ladder/pilot_think_DYN`. `housho-serve` SHA-256 `b6cafbac3293d2b1c5cbc2c60f5a5e16a3eeac238ddb6aff2a49eceb361e752e` |
| `build-ledger` (22:14) | `3aaba84` (server-side ledger: counters in the scheduler, the KV manager and the agent runtime; `docs/token-ledger.md`) | the registered runs, started again from the pilot baseline (`dev_ladder_ledger/`). `housho-serve` SHA-256 `5530d7e5dda9ea7dcd3ddaf336803d8ee15978a0cd82e609f13ea88dc84a0651`. The P0 tests were run again on it: `results/ledger/build_ledger/` |

* The fault of 1.1 needs the host tier and evictions. Conditions A and B ran without the tier; C had it but never
  evicted (0 evictions, 0 restores). The deadlock of 1.2 needs a full pool; all three had 0 memory waits. The
  A/B/C results are therefore not affected by either defect.
* None of the registered sweep ran before the fix, so all of it runs on one binary. Model, tasks, budgets and
  scoring are unchanged.
* Every job directory now has `binary.txt` (path, SHA-256, build time, source commit). Results of different
  binaries are not pooled without saying so; a comparison of a later condition with A/B/C is a comparison across
  binaries and is labelled as such. For such a pair, `mem_defers = 0` and zero evictions in the later run mean
  the changed code paths made no scheduling or memory decision in it.

## 5. What is established and what is not

Established by test: under the staged pressure above every job ends with a result or an explicit error; logits
after repeated eviction and restore, forks and aborted transfers equal those of an engine that never evicts;
the memory checker reports no invalid access; restore time is unchanged.

Not established: any effect of the host tier on task success or throughput in agent runs (no agent run has
evicted yet); behaviour at 65,536-token contexts for hours (section 6 covers five minutes per setting); the
engine-level tests use the first four layers, so the full depth is covered only by the scheduler-level test and
the single-context check.

## 6. Load at 65,536-token contexts (2026-12-21, `build-ledger`, after the fix)

`scripts/vcm_load.sh`: synthetic agents, each holding a context of up to 65,536 positions that is rebuilt at
56,000; 301 s per setting; KV pool 12 GiB with the host tier on. Raw output, per-step timings, GPU telemetry and
host memory: `results/native_cuda/vcm_load/a{4,8,16}_ctx64k.*`. This is a load test of the memory tier, not a
task benchmark; the token rates are those of this synthetic load.

| Contexts | Exit | Evictions / restores | To host / back to GPU | Memory waits | Generated tok/s (all contexts) | Prefill tok/s | Rebuild share of prefill | Decode step p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| 4 | 0 | 0 / 0 | 0 / 0 | 0 | 18.0 | 396 | 0.93 | 49 / 1,285 ms |
| 8 | 0 | 7 / 5 | 9.7 GB / 8.1 GB | 0 | 29.8 | 408 | 0.93 | 61 / 1,584 ms |
| 16 | 0 | 38 / 25 | 29.9 GB / 39.1 GB | 0 | 9.6 | 566 | 0.97 | 68 / 1,972 ms |

* All three settings ended normally: no illegal access, no hang, no error line in the logs, no memory wait.
  With 16 contexts the pool was under continuous pressure (38 evictions, 25 restores). 15,859 pages left the GPU
  without a copy because a valid host copy of them already existed (`pages_dropped`); they were restored from it
  later. No page was computed again. (An earlier version of this line said "dropped and recomputed"; that was a
  misreading of the counter.)
* At 16 contexts the GPU spends almost all of its time evaluating prompts again: 59 prompt tokens per generated
  token, 1.6 completed turns per context in five minutes. The setting works; it is not a useful operating point.
  Cause, analysed in [prefill-amplification.md](prefill-amplification.md): the load generator itself rebuilds
  each context at its length limit (about 20 prompt tokens per new token by construction), and the scheduler
  starved the decoding contexts beside the prompt chunks. Evictions caused none of the prompt tokens.
* The GPU was at its thermal limit throughout (84 °C mean in all three; throttled in 57, 60 and 60 of 60 samples; 77.7 GiB of
  VRAM in use at 16 contexts). The rates above are throttled rates and are not compared across settings
  as engine speeds.
