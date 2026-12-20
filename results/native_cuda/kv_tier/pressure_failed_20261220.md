# Memory-pressure test through the scheduler: both runs failed (2026-12-20)

> Resolved later the same day: causes, fix and the tests that now pass are in `docs/vcm-memory-pressure-p0.md`
> (outputs in `p0/`). The text below is the record as written at the time of the failure.

`tests/test_kv_pressure.cpp`, binary `build-native2/test_kv_pressure` (source of commit 1b33c52), real model,
positional pool 0.25 GiB (about 9,400 positions), six contexts of 3,000 tokens each generating 64 tokens.

| Run | Environment | Exit code | Output |
|---|---|---|---|
| `pressure_no_host_tier` | `HOUSHO_NATIVE_KV_GIB=0.25` | 1 | empty: the test ends with `_Exit(1)` when a check fails and its buffered output was lost. Which check failed (a job still waiting after 240 s, or another) is therefore not known |
| `pressure_host_tier` | `HOUSHO_NATIVE_KV_GIB=0.25 HOUSHO_KV_HOST_GIB=2` | 134 (abort) | `terminate called after throwing an instance of 'std::runtime_error' what(): event: an illegal memory access was encountered` |

What this means:

* With the host tier on, the engine crashed under allocation pressure with several contexts in the scheduler.
  The message comes from a CUDA event call that reports an earlier fault of an asynchronous kernel or copy: some
  kernel or transfer touched an invalid address. The single-context checks (`check_*.txt`, including eviction by
  pressure) do not cover several contexts being evicted and restored while others are in the same step.
* The claim "virtual context memory is integrated in the scheduler" is **not verified**; under pressure it is
  broken. The development run with the tier enabled (condition C) never evicted anything and is unaffected.
* Without the tier the outcome is unknown beyond "at least one check failed".

Not done yet, because the GPU is running the registered comparisons: finding the faulting access (rerun with
`CUDA_LAUNCH_BLOCKING=1`), and rerunning the first case with unbuffered output (the test now flushes).
Code reading so far ruled out one cause: scheduler commands, including the prefetch at job arrival, run on the
scheduler's own thread between steps, not concurrently with a step.

The long-context load test queued after the thinking-budget runs (`scripts/vcm_load.sh`) uses the same path and
is expected to hit the same defect unless it is fixed first.
