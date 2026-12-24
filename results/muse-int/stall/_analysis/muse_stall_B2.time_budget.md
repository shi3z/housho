## muse_stall_B2

wall 1792.6 s, GPU busy 1732.9 s (idle 3.3 %), 113157 generated + 291774 prefill tokens, 63.1 tok/s wall, 65.3 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1151.3 | 64.23 | MEASURED | pure_decode_step_s (24152 steps) |
| decode: decoding rows of mixed steps | 5.5 | 0.31 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 573.9 s MEASURED, 445 steps) |
| new prefill | 501.1 | 27.96 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 7.6 s MEASURED) |
| re-prefill after compaction | 74.9 | 4.18 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (50966 of 291774 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.08) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.4 | 0.30 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.315 s, whole-vocabulary reads 0.000 s, host sampling 0.737 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (113157 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.018 (stop conditions, latency records) + finish_s 0.001 (270 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.020 + post_history_s 0.013 (of it snapshot_copy_s 0.000) + post_rest_s 0.001; the five rows sum to post_step_s = 5.472 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 15.9 | 0.89 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 54.1 s MEASURED) |
| GPU idle, no job: before the first step | 3.5 | 0.20 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 54.1 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 35.2 | 1.96 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 54.1 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 54.1 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1792.4 | 99.99 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1269.7 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1269.7, 'E2 pure-decode curve': 1109.1, 'E2 scaled by clock': 1372.1}; error +-131.5 s; rows rule (not used) 483.4 s; c = 1.587 ms per prompt token; telemetry check: 0.219 of samples work without emitting tokens (estimated prefill 32.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1051.1 s, model calls 9261.1 s, rebuilds 80.9 s, session queue 3.1 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 4.98 time-weighted (DERIVED), 4.59 per decode step (DERIVED); 70.4 ms per step; decode alone 47.0 ms per decode step and 97.8 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 11 | 0.0 | 7.6 | 0.4 |
| 1 | 5050 | 20.5 | 207.7 | 12.0 |
| 2-4 | 7242 | 29.4 | 492.4 | 28.4 |
| 5-8 | 12305 | 50.0 | 1025.1 | 59.2 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 276 | 0.10 | 0.09 | 0.09 | 3.62 | 2.78 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 272 | 2.04 | 1.73 | 7.55 | 7.55 | 8.22 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 24608 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1732.866 | 70.4188 | 99.68 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 96.968 | 3.9405 | 5.58 |  | 61699 | engine_enqueue_s (of it preparing uploads 0.287 s) |
| - of it: host waiting for the GPU to finish the step | 1635.815 | 66.4749 | 94.10 | 24604 | 18 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.315 | 0.1347 | 0.19 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.3146 (113157 calls); rows: greedy 0, candidates 113157, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.279 | 0.1332 | 0.19 | 24604 | 18853 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.737 | 0.0299 | 0.04 |  |  | host_sample_s 0.7369 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.034 | 0.0014 | 0.00 |  |  | callback_s 0.0151 (113157 on_token calls: agent budgets) + token_process_s 0.0179 (stop conditions, records) + finish_s 0.0013 (270 jobs) |
| scheduler (planning, accounts, histories) | 1.495 | 0.0608 | 0.09 |  |  | step_plan_s 0.109 (rotate_s 0.001, defrag_s 0.083, of it relocation_s 0.077) + post_account_s 0.020 + post_history_s 0.013 + post_rest_s 0.001 + rest of token_choice_s 1.352 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 11.8 | 14.0 |
| 2-4 | 24.5 | 26.6 |
| 5-8 | 63.8 | 59.4 |
| mean | 5.40 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1368.1 | 1.1 % | 97.9 % | 0.7 % | 54.6 % | 9.0 % | 34.3 % |
| s2 | dna-assembly | 1566.5 | 1.2 % | 98.1 % | 0.5 % | 60.0 % | 1.6 % | 36.5 % |
| s3 | fix-ocaml-gc | 1107.6 | 17.9 % | 80.6 % | 1.0 % | 41.9 % | 10.2 % | 28.5 % |
| s4 | install-windows-3.11 | 1753.8 | 16.1 % | 82.9 % | 0.6 % | 53.6 % | 5.9 % | 23.4 % |
| s5 | large-scale-text-editing | 1199.6 | 12.3 % | 86.3 % | 1.0 % | 47.8 % | 0.8 % | 37.7 % |
| s6 | mailman | 1577.1 | 10.1 % | 86.8 % | 2.3 % | 51.2 % | 8.5 % | 27.1 % |
| s7 | rstan-to-pystan | 967.8 | 23.3 % | 75.4 % | 0.7 % | 39.9 % | 5.0 % | 30.4 % |
| s8 | qemu-startup | 903.2 | 0.5 % | 98.3 % | 0.6 % | 51.2 % | 2.3 % | 44.8 % |

Thermal (MEASURED, telemetry): throttled 99.1 % of the working samples (thermal 98.1 %), mean clock 1140 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 63.1 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 65.3 | 1.03 | decode_tokens / busy_s |
| no time with every agent in a tool | 63.7 | 1.01 | wall - idle_all_in_tool |
| no re-prefill | 65.9 | 1.04 | wall - re-prefill |
| no re-prefill and no GPU idle | 68.3 | 1.08 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 93.0 | 1.47 | wall - prefill |
| decode only at the measured rows per step | 97.8 | 1.55 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.46 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 86.7 | 1.37 | step/rows + 2.58 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 83.8 | 1.33 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.90 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 109.3 | 1.73 | step/rows + 2.58 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 105.6 | 1.67 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.36 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 124.3 | 1.97 | step/rows + 2.58 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 120.2 | 1.90 | the line above x busy_s / wall |
