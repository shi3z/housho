# Cooperative workload: results (NOT Terminal-Bench; development measurements)

Protocol and metric definitions: `benchmarks/coop/PROTOCOL.md`. Table: `summary.csv` (one row per cell, written by
`benchmarks/coop/summarize.py` from the per-cell JSON files, which stay untracked in `raw/`). Slot logs:
`results/muse-int/slot_logs/3zzb*_int_coop_*.log`.

**Status: every ratio from the single runs is PROVISIONAL.** Each cell was one run, several cells per process on a
GPU at 84-85 C with the clock between 675 and 1,320 MHz; drivers v16 and v18; and the `unaware` arm (called
`independent` before driver v20) used another prompt layout (assignment before the material) and generated fewer
tokens per worker (mean 204-206 against 286-306 at 2K). The repeated measurements (protocol addendum 2: 6 conditions
x 3 arms x 3 repetitions, identical token sequences, one build, each arm its own process from <= 68 C) replace them
as the basis of every comparison; their rows carry `driver` = v20 and are aggregated in `repeats.csv`.

## Repeated measurements (protocol addendum 2; `repeats.csv`) - the basis of every comparison

6 conditions x 3 arms x 3 repetitions = 54 runs, driver v20, every run its own process started at 67-68 C, arm order
rotated, official sampling, identical token sequences. In every condition the three arms produced the SAME replies
(equal reply hash, equal generated tokens in all 9 runs of a condition), all assignments succeeded (0 errors): the
arms differ in time and memory only, and reuse is identical to uncached evaluation under the official sampling too.
Cells: mean (min-max) over 3 repetitions. Wall per assignment = wall / completed assignments (total elapsed time
divided by assignments). "Done" = time from the start of the cell to an assignment's completion (p50 / p95 over the
workers, then mean and range over the repetitions).

| condition | arm | prompt rows | generated | wall s | wall / assignment s | done p50 s | done p95 s | clock MHz | temp C | power W |
|---|---|---|---|---|---|---|---|---|---|---|
| 2,048 x 32, private 128 | independent | 72270 | 9142 | 75.2 (73.8-77.5) | 2.35 | 63.2 (62.1-65.3) | 67.1 (65.7-69.7) | 1253 | 68-85 | 255 |
| 2,048 x 32, private 128 | auto | 8785 | 9142 | 34.4 (30.8-41.4) | 1.07 | 24.2 (21.1-30.4) | 27.1 (23.6-34.2) | 1390 | 60-82 | 264 |
| 2,048 x 32, private 128 | fork | 8785 | 9142 | 32.0 (30.9-34.1) | 1.00 | 22.2 (21.1-24.2) | 24.8 (23.7-26.9) | 1389 | 68-81 | 279 |
| | **independent / fork** | 8.2 x rows | equal | **2.35 x** (2.16-2.51) | | 2.85 x | | | | |
| 2,048 x 64, private 128 | independent | 144600 | 19610 | 143.3 (137.3-150.1) | 2.24 | 130.6 (124.6-137.2) | 137.6 (131.6-144.3) | 1095 | 67-85 | 220 |
| 2,048 x 64, private 128 | auto | 15550 | 19610 | 42.6 (42.2-43.4) | 0.67 | 31.6 (31.2-32.4) | 37.5 (37.1-38.4) | 1364 | 68-84 | 289 |
| 2,048 x 64, private 128 | fork | 15550 | 19610 | 42.5 (42.2-42.8) | 0.66 | 31.4 (31.1-31.7) | 37.4 (37.1-37.8) | 1360 | 67-84 | 292 |
| | **independent / fork** | 9.3 x rows | equal | **3.37 x** (3.21-3.55) | | 4.17 x | | | | |
| 2,048 x 32, private 2,048 | independent | 133700 | 8374 | 139.6 (138.1-140.4) | 4.36 | 121.6 (120.4-122.5) | 126.3 (124.9-127.1) | 1147 | 68-85 | 224 |
| 2,048 x 32, private 2,048 | auto | 70220 | 8374 | 89.2 (86.2-93.0) | 2.79 | 72.1 (69.2-75.5) | 77.0 (73.9-80.8) | 1263 | 68-85 | 251 |
| 2,048 x 32, private 2,048 | fork | 70220 | 8374 | 87.9 (86.3-90.9) | 2.75 | 70.6 (69.3-72.7) | 75.7 (74.0-78.7) | 1257 | 67-85 | 250 |
| | **independent / fork** | 1.9 x rows | equal | **1.59 x** (1.52-1.63) | | 1.72 x | | | | |
| 8,192 x 32, private 128 | independent | 268900 | 8777 | 289.0 (285.7-291.8) | 9.03 | 277.3 (274.0-280.0) | 283.7 (280.5-286.7) | 1077 | 68-85 | 206 |
| 8,192 x 32, private 128 | auto | 14930 | 8777 | 48.3 (38.9-67.0) | 1.51 | 36.7 (28.6-52.9) | 42.2 (32.9-60.7) | 1385 | 68-83 | 268 |
| 8,192 x 32, private 128 | fork | 14930 | 8777 | 40.2 (38.8-42.8) | 1.25 | 29.7 (28.6-31.9) | 34.2 (32.8-36.9) | 1384 | 68-84 | 263 |
| | **independent / fork** | 18.0 x rows | equal | **7.19 x** (6.68-7.53) | | 9.32 x | | | | |
| 8,192 x 32, private 2,048 | independent | 330300 | 7666 | 368.5 (362.8-375.1) | 11.52 | 353.0 (348.4-357.8) | 360.6 (354.9-367.4) | 1051 | 67-85 | 202 |
| 8,192 x 32, private 2,048 | auto | 76370 | 7666 | 118.7 (110.0-135.3) | 3.71 | 105.5 (97.6-120.3) | 110.3 (101.3-127.2) | 1222 | 67-85 | 238 |
| 8,192 x 32, private 2,048 | fork | 76370 | 7666 | 121.2 (108.4-146.6) | 3.79 | 106.9 (96.2-128.2) | 112.8 (100.0-138.4) | 1212 | 68-85 | 244 |
| | **independent / fork** | 4.3 x rows | equal | **3.04 x** (2.47-3.46) | | 3.30 x | | | | |
| 16,384 x 8, private 128 | independent | 132800 | 2061 | 164.9 (159.3-168.4) | 20.61 | 162.8 (157.2-166.3) | 164.9 (159.3-168.4) | 1092 | 68-85 | 214 |
| 16,384 x 8, private 128 | auto | 18070 | 2061 | 30.9 (29.9-32.7) | 3.86 | 29.0 (28.1-30.8) | 30.9 (29.9-32.7) | 1373 | 67-81 | 275 |
| 16,384 x 8, private 128 | fork | 18070 | 2061 | 32.3 (30.0-36.9) | 4.04 | 30.4 (28.1-35.0) | 32.3 (30.0-36.9) | 1367 | 68-81 | 289 |
| | **independent / fork** | 7.3 x rows | equal | **5.11 x** (4.32-5.62) | | 5.35 x | | | | |

Reading it:

- Measured wall ratio independent / fork (equal prompts, equal generated tokens): see the bold rows. The ratio in
  prompt rows is larger than the ratio in wall time because the generated tokens (equal in all arms) cost the same.
- The independent arm runs longer and therefore hotter: its mean clock is 1,050-1,250 MHz against 1,360-1,390 MHz
  for the short arms (throttle reasons 0x4 and 0x20 during load, power 200-255 W against 250-290 W). Part of its wall
  time is thermal; all arms started from <= 68 C, which is the condition a user gets.
- `wall_ms_per_work_row` (in `repeats.csv`) is LOWER for the independent arm (0.9-1.2 ms against 1.1-2.0 ms): a
  prompt row in a 1,024-row chunk is cheaper than a generated row in a decode step, so "rows per second" favours
  the arm that evaluates redundant prompt rows. It is a cost-per-row figure, not a productivity figure.
- Automatic sharing (single flight) against preload-and-fork: same rows, same replies; wall within the run-to-run
  range in every condition (2K x 64: 42.6 against 42.5 s; the single-run difference of 27 % was not reproduced).
  Outliers exist in both arms (auto 67.0 s at 8K x 32 and 41.4 s at 2K x 32, fork 146.6 s at 8K x 32 private 2,048);
  the 67.0 s run had 26-60 % GPU utilisation during decoding; a re-run with the scheduler's time accounts printed
  (`3zzb9e1zz`) gave 38.8 s auto against 38.9 s fork with the scheduler busy 38.5 of 38.8 s, so the cause was outside
  the mechanism (not identified; other lanes share the host).

## Common material before the fork or loaded by each worker after it (from the repeats; arithmetic on measured values)

- Material every worker needs: before the fork. 2,048 extra tokens held privately by each of 32 workers cost
  +55.9 s wall at 2K (87.9 against 32.0 s) and +81.0 s at 8K (121.2 against 40.2 s); the same tokens in the common
  part cost about 1.2-1.5 s once (preload 1.2 s per 2K, 6.2 s per 8K).
- Material only some workers need: preloading M tokens costs M rows once plus a longer context for ALL workers
  (fork 8K x 32 against fork 2K x 32, same assignments: +8.2 s wall, of which 5.0 s preload; done p50 29.7 against
  22.2 s); loading it after the fork costs k x M rows for the k workers that need it. In prompt rows the preload wins
  from k = 2; in wall time for the whole group it wins when k x (M / 813 rows/s) exceeds the extra decode cost of the
  longer context for the others - at these sizes from about k = 2-3 of 32. In K/V memory the preload is M positions
  once against k x M.
- The same token run appended to DIFFERENT histories shares nothing (its K/V depends on everything before it): a
  result that several workers load after their histories diverged is evaluated once per worker, whatever the order.
- Not measured here: whether unneeded common material changes SUCCESS (all assignments succeeded in every arm; the
  assignments of this workload are too easy to show it).

## Three-level cell (protocol addendum 3; one run per arm, each its own process from <= 68 C; logs `3zzbca`, `3zzbcb`)

2,048 system + 8,192 project + 2 groups x 4,096 group material, 16 workers per group (32), one assignment each. The
existing fork mechanism expresses the levels as a fork of a fork of a fork: no new manager was written.

| arm | prompt rows | preload s | all started s | wall s | done p50 / p95 s | global K/V GB | replies |
|---|---|---|---|---|---|---|---|
| `uncached3` (every worker evaluates all levels) | 460,920 | 0 | 587.7 | 598.4 | 590.1 / 596.7 | 6.23 | reference |
| `flat3` (levels 1+2 shared, group level private) | 143,480 | 8.2 | 196.0 | 215.9 | 211.3 / 214.6 | 2.01 | equal |
| `auto3` (ONE declared boundary, single flight) | 30,840 | 0 | 28.0 | 47.0 | 42.1 / 45.8 | 0.51 | equal |
| `hier` (three levels shared) | 20,600 | 17.0 | 19.6 | 37.9 | 33.2 / 36.7 | 0.37 | equal |

Official sampling, 6,439 generated tokens in every arm, 32 of 32 succeeded in every arm; the reply hash is equal in
all four arms under the official sampling and, in a separate greedy run of all four arms, token-identical to the
uncached arm (7,310 tokens). Measured ratios against uncached: hier 22.4 x fewer rows, 15.8 x less wall; against
flat: 7.0 x fewer rows, 5.7 x less wall. One run per arm: provisional as a timing, exact as a row count.
The automatic arm evaluates levels 1+2 once per group (10,240 rows more than `hier`): one declared boundary cannot
express two levels. Several boundaries per job would close that gap; it is not built, because no real-agent prompt
measured so far has more than one common level (census section 8).

## Arms

| arm | prompt | sharing |
|---|---|---|
| `unaware` | assignment FIRST, then private notes, then the common material | none possible |
| `independent` | identical to fork / auto (common, private, assignment) | none (no declared prefix) |
| `auto` | identical | declared prefix + `HOUSHO_PREFIX_WAIT=1` (single flight) |
| `fork` | identical | common part preloaded once, workers forked from it |
| `uncached3`, `flat3`, `hier`, `auto3` | three-level cell (addendum 3) | none / 1 level / 3 levels / one declared boundary |

## Columns

| column | meaning |
|---|---|
| `arm`, `common_tokens`, `children`, `private_tokens` | the cell: arm, common prefix L, workers N, private notes P per worker |
| `logical_prompt_tokens` | prompt tokens the workers hold in their contexts (submitted + inherited): what an engine without sharing would evaluate |
| `prompt_rows_evaluated` | PHYSICAL prompt rows the GPU evaluated |
| `dedup_ratio` | 1 - physical / logical prompt rows |
| `physical_prefill_tok_s`, `logical_prefill_tok_s` | prompt rows evaluated / wall; logical prompt tokens / wall. The logical rate is NOT a speed of the engine |
| `physical_decode_tok_s`, `logical_decode_tok_s` | generated tokens / wall; equal (no generated token is shared) |
| `repeated_rows`, `common_evaluations` | rows of the common part evaluated more than once; times the common part was evaluated |
| `preload_s` | fork arms: time to evaluate the shared levels before the first worker is created |
| `all_started_s`, `ttft_p50_s`, `ttft_p95_s`, `ttft_max_s` | time from the start of the cell to the first generated token of the last / median / p95 / last worker (preload included) |
| `wall_s` | start of the cell to the last worker's result; model loading excluded |
| `generated`, `tok_s_wall` | generated tokens of all workers; generated / wall (wall-clock generation rate) |
| `completed`, `success`, `errors` | turns that ended within 1,024 tokens; of them with the expected declaration in the visible answer; scheduler errors |
| `wall_s_per_completed`, `wall_s_per_success` | `wall_s` / completed (/ success): TOTAL elapsed time divided by assignments, not the duration of one assignment |
| `kv_positions_used` | K/V positions allocated at the end of the cell |
| `generated_per_completed`, `prompt_rows_per_completed`, `work_rows_per_completed` | per assignment: generated tokens; physical prompt rows; their sum (rows the GPU computed) |
| `wall_ms_per_work_row` | `wall_s` / (prompt rows + generated tokens): the work-normalised cost |
| `done_mean_s`, `done_p50_s`, `done_p95_s` | per assignment: start of the cell -> its completion (driver v19 on; empty before) |
| `own_mean_s`, `own_p50_s`, `own_p95_s` | per assignment: the first batch carrying the worker's job -> its completion (v19 on) |
| `driver` | driver build of the row |
| `global_*`, `local_*` | K/V pools at the end of the prompt phase: bytes in use, bytes saved by sharing, share ratio |
| `census_*` | `HOUSHO_DUP_CENSUS` counters of the decode phase (rows whose context shares positions, positions shared) |
| `mean_generated_per_worker`, `mean_reasoning_tokens` | per worker: generated tokens, of them reasoning |

## Cells not run

- `unaware` (old independent layout), private 128: 16K x 64, 32K x 32, 32K x 64 (1.0-2.1 M prompt rows each, 20-45
  minutes each at the measured 800 rows/s); private 512 and 2,048: 16K and 32K at every N.
- `auto`: private 512 and 2,048 (it evaluates the same rows as `fork`; covered by repeat conditions 2 and 4).
- `independent` (identical prompt): only the six repeat conditions.
- N = 8 and 64 at private 512 / 2,048 in every arm.
