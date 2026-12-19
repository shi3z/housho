# Run 5: native CUDA engine (snapshot, run still in progress)

First run of the software-development benchmark on the native engine
(`bench_swe_native`, f16 recurrent state, 60.21 GiB engine allocation).
Command: `BIN=build-native EXE=bench_swe_native COOL=62 scripts/run_swe.sh <model> results/native_swe C E E4 E8`.
Conditions run one at a time, unlike run 4 (five conditions concurrently on the old
backend), so wall times and throughput of the two runs are not comparable and are kept
in separate directories.

Snapshot taken on 2026-12-20 while condition E4 was at stage 5; E8 had not started.

| condition | stage 1 | stages 2-6 | hidden tests | wall s | generated tok/s | VRAM peak MiB |
|---|---|---|---|---|---|---|
| C (single agent) | 9/9 in 874 s | 0 passed, turn or time limit | 9/52 | 4,977 | 18.9 | 65,464 |
| E (adaptive workers) | 9/9 in 847 s | 0 passed, turn limit | 9/52 | 4,683 | 17.0 | 72,250 |
| E4 (4 worker places) | 9/9 in 1,053 s | 0 passed in stages 2-4 so far | 9/33 so far | - | - | 72,250 |

What this shows, and what it does not:

* Stage 1 completes with all hidden tests in every condition.
* No condition passed a single hidden test after stage 1, and `tok_code` is 0 in every
  later stage: the agent reads and plans until the turn limit without writing code.
  On the old backend, condition C reached 16/52 in run 4. **This is a regression in task
  outcome and its cause has not been established.** Candidates not yet separated: the
  f16 state, the native engine's behaviour after context compaction and rebuild
  (`rebuild_s`, 12-30 compactions per stage), the chat template, or run-to-run variance
  of the task itself (run 4's condition E also stalled at 4/52).
* E and E4 planned no tasks and started no workers (`tasks` 0, `workers_peak` 0), so
  they are single-agent runs in effect. This run says nothing about multi-agent speed.
* The GPU was thermally throttled for 87-88% of the time (max 86 C).
* 17-19 generated tok/s is one sequence decoding; it is not the engine's throughput.

Until the regression is explained, f16 state is not adopted as the standard
configuration and no completion-time claim is made for the native engine.
