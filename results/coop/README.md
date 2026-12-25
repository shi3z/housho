# Cooperative workload: results (NOT Terminal-Bench; development measurements)

Protocol and metric definitions: `benchmarks/coop/PROTOCOL.md`. Table: `summary.csv` (one row per cell, written by
`benchmarks/coop/summarize.py` from the per-cell JSON files, which stay untracked in `raw/`). Slot logs:
`results/muse-int/slot_logs/3zzb*_int_coop_*.log`.

**Status: every ratio from the single runs is PROVISIONAL.** Each cell was one run, several cells per process on a
GPU at 84-85 C with the clock between 675 and 1,320 MHz; drivers v16 and v18; and the `unaware` arm (called
`independent` before driver v20) used another prompt layout (assignment before the material) and generated fewer
tokens per worker (mean 204-206 against 286-306 at 2K). The repeated measurements (protocol addendum 2: 6 conditions
x 3 arms x 3 repetitions, identical token sequences, one build, each arm its own process from <= 68 C) replace them
as the basis of every comparison; their rows carry `driver` = v20.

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
