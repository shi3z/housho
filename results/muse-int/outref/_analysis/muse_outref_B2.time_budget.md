## muse_outref_B2

wall 1873.5 s, GPU busy 1823.6 s (idle 2.7 %), 131085 generated + 484645 prefill tokens, 70.0 tok/s wall, 71.9 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1015.7 | 54.21 | MEASURED | pure_decode_step_s (22230 steps) |
| decode: decoding rows of mixed steps | 7.2 | 0.38 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 804.1 s MEASURED, 690 steps) |
| new prefill | 536.5 | 28.63 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 3.9 s MEASURED) |
| re-prefill after compaction | 264.3 | 14.11 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (194799 of 484645 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.09) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.9 | 0.31 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.070 s, whole-vocabulary reads 0.000 s, host sampling 0.863 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (131085 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.018 (stop conditions, latency records) + finish_s 0.002 (366 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.016 + post_history_s 0.013 (of it snapshot_copy_s 0.002) + post_rest_s 0.001; the five rows sum to post_step_s = 5.928 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 4.2 | 0.22 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 43.8 s MEASURED) |
| GPU idle, no job: before the first step | 3.5 | 0.19 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 43.8 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 36.6 | 1.95 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 43.8 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 43.8 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1873.5 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1118.1 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1118.1, 'E2 pure-decode curve': 1079.3, 'E2 scaled by clock': 1352.9}; error +-136.8 s; rows rule (not used) 387.4 s; c = 1.456 ms per prompt token; telemetry check: 0.268 of samples work without emitting tokens (estimated prefill 42.7 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 792.2 s, model calls 10816.7 s, rebuilds 283.6 s, session queue 3.2 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 5.54 time-weighted (DERIVED), 5.70 per decode step (DERIVED); 79.5 ms per step; decode alone 44.6 ms per decode step and 128.2 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 5 | 0.0 | 3.9 | 0.2 |
| 1 | 1431 | 6.2 | 68.0 | 3.7 |
| 2-4 | 3399 | 14.8 | 417.6 | 22.9 |
| 5-8 | 18090 | 78.9 | 1334.1 | 73.2 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 385 | 0.11 | 0.09 | 0.09 | 1.73 | 2.71 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 368 | 1.68 | 1.73 | 7.55 | 15.77 | 10.00 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 22925 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1823.617 | 79.5471 | 99.67 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 96.813 | 4.2230 | 5.29 |  | 100713 | engine_enqueue_s (of it preparing uploads 0.256 s) |
| - of it: host waiting for the GPU to finish the step | 1726.712 | 75.3201 | 94.37 | 22922 | 23 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.071 | 0.1339 | 0.17 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.0705 (131085 calls); rows: greedy 0, candidates 131085, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.034 | 0.1323 | 0.17 | 22922 | 23444 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.863 | 0.0376 | 0.05 |  |  | host_sample_s 0.8626 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.030 | 0.0013 | 0.00 |  |  | callback_s 0.0106 (131085 on_token calls: agent budgets) + token_process_s 0.0179 (stop conditions, records) + finish_s 0.0017 (366 jobs) |
| scheduler (planning, accounts, histories) | 2.085 | 0.0910 | 0.11 |  |  | step_plan_s 0.121 (rotate_s 0.000, defrag_s 0.093, of it relocation_s 0.088) + post_account_s 0.016 + post_history_s 0.013 + post_rest_s 0.001 + rest of token_choice_s 1.934 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 3.3 | 4.1 |
| 2-4 | 10.7 | 11.7 |
| 5-8 | 86.0 | 84.2 |
| mean | 6.10 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1711.0 | 0.8 % | 97.7 % | 1.2 % | 52.2 % | 10.1 % | 35.4 % |
| s2 | dna-assembly | 1727.3 | 2.3 % | 96.8 % | 0.7 % | 51.7 % | 2.1 % | 43.0 % |
| s3 | install-windows-3.11 | 1833.4 | 12.3 % | 85.7 % | 1.4 % | 48.7 % | 4.5 % | 32.5 % |
| s4 | fix-ocaml-gc | 1731.0 | 1.4 % | 97.0 % | 1.3 % | 51.6 % | 13.8 % | 31.7 % |
| s5 | large-scale-text-editing | 1201.7 | 13.5 % | 85.1 % | 1.0 % | 43.2 % | 0.5 % | 41.4 % |
| s6 | qemu-startup | 899.6 | 1.3 % | 97.0 % | 1.0 % | 50.6 % | 2.8 % | 43.5 % |
| s7 | mailman | 1775.5 | 4.1 % | 93.9 % | 1.4 % | 50.3 % | 9.1 % | 34.5 % |
| s8 | rstan-to-pystan | 1066.6 | 22.7 % | 75.7 % | 1.0 % | 38.6 % | 7.4 % | 29.6 % |

Thermal (MEASURED, telemetry): throttled 97.4 % of the working samples (thermal 94.7 %), mean clock 1125 of 1410 MHz, mean 83.3 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 70.0 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 71.9 | 1.03 | decode_tokens / busy_s |
| no time with every agent in a tool | 70.1 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 81.5 | 1.16 | wall - re-prefill |
| no re-prefill and no GPU idle | 84.1 | 1.20 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 122.2 | 1.75 | wall - prefill |
| decode only at the measured rows per step | 128.2 | 1.83 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.22 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 79.6 | 1.14 | step/rows + 3.70 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 77.5 | 1.11 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.52 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 98.3 | 1.41 | step/rows + 3.70 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 95.7 | 1.37 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.84 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 110.4 | 1.58 | step/rows + 3.70 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 107.4 | 1.54 | the line above x busy_s / wall |
