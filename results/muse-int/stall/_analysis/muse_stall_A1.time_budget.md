## muse_stall_A1

wall 1935.4 s, GPU busy 1844.4 s (idle 4.7 %), 118000 generated + 360136 prefill tokens, 61.0 tok/s wall, 64.0 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1219.4 | 63.00 | MEASURED | pure_decode_step_s (27789 steps) |
| decode: decoding rows of mixed steps | 5.1 | 0.26 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 557.2 s MEASURED, 496 steps) |
| new prefill | 480.9 | 24.84 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 67.8 s MEASURED) |
| re-prefill after compaction | 139.1 | 7.19 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (104021 of 360136 prompt rows) |
| scheduler: planning a step | 0.2 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.13) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 9.9 | 0.51 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.836 s, whole-vocabulary reads 0.000 s, host sampling 0.850 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (118000 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.045 (stop conditions, latency records) + finish_s 0.003 (291 jobs ended) |
| after decode: accounts, histories, snapshots | 0.1 | 0.00 | MEASURED | post_account_s 0.041 + post_history_s 0.021 (of it snapshot_copy_s 0.001) + post_rest_s 0.002; the five rows sum to post_step_s = 10.110 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 50.2 | 2.60 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 80.7 s MEASURED) |
| GPU idle, no job: before the first step | 4.0 | 0.21 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 80.7 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 27.0 | 1.39 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 80.7 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 80.7 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1935.4 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1349.9 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1349.9, 'E2 pure-decode curve': 1253.6, 'E2 scaled by clock': 1501.0}; error +-123.7 s; rows rule (not used) 454.3 s; c = 1.373 ms per prompt token; telemetry check: 0.214 of samples work without emitting tokens (estimated prefill 32.0 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1702.5 s, model calls 8601.8 s, rebuilds 142.8 s, session queue 2.9 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 4.33 time-weighted (DERIVED), 4.16 per decode step (DERIVED); 65.1 ms per step; decode alone 43.3 ms per decode step and 96.4 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 58 | 0.2 | 67.8 | 3.7 |
| 1 | 7824 | 27.6 | 308.1 | 16.7 |
| 2-4 | 6916 | 24.4 | 539.8 | 29.3 |
| 5-8 | 13545 | 47.8 | 928.8 | 50.4 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 303 | 0.06 | 0.09 | 0.09 | 0.83 | 1.59 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 293 | 1.79 | 1.73 | 7.55 | 7.55 | 9.57 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 28343 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1844.445 | 65.0759 | 99.44 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 105.785 | 3.7323 | 5.70 |  | 63256 | engine_enqueue_s (of it preparing uploads 0.562 s) |
| - of it: host waiting for the GPU to finish the step | 1738.517 | 61.3385 | 93.73 | 28298 | 17 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.837 | 0.1354 | 0.21 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.8365 (118000 calls); rows: greedy 0, candidates 118000, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.789 | 0.1337 | 0.20 | 28298 | 17070 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.850 | 0.0300 | 0.05 |  |  | host_sample_s 0.8501 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.096 | 0.0034 | 0.01 |  |  | callback_s 0.0486 (118000 on_token calls: agent budgets) + token_process_s 0.0446 (stop conditions, records) + finish_s 0.0026 (291 jobs) |
| scheduler (planning, accounts, histories) | 5.511 | 0.1945 | 0.30 |  |  | step_plan_s 0.184 (rotate_s 0.001, defrag_s 0.135, of it relocation_s 0.123) + post_account_s 0.041 + post_history_s 0.021 + post_rest_s 0.002 + rest of token_choice_s 5.263 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 19.4 | 22.5 |
| 2-4 | 24.1 | 25.2 |
| 5-8 | 56.5 | 52.3 |
| mean | 4.74 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1423.0 | 1.5 % | 97.4 % | 1.1 % | 56.8 % | 9.6 % | 31.0 % |
| s2 | dna-assembly | 1487.1 | 1.4 % | 97.8 % | 0.7 % | 58.2 % | 2.4 % | 37.2 % |
| s3 | fix-ocaml-gc | 1059.5 | 39.1 % | 59.3 % | 1.1 % | 32.2 % | 7.5 % | 19.6 % |
| s4 | install-windows-3.11 | 1904.5 | 28.1 % | 70.7 % | 0.9 % | 45.5 % | 6.5 % | 18.8 % |
| s5 | large-scale-text-editing | 1199.6 | 23.6 % | 74.8 % | 1.3 % | 44.2 % | 0.8 % | 29.8 % |
| s6 | mailman | 1581.6 | 7.5 % | 90.9 % | 1.1 % | 54.7 % | 8.3 % | 27.8 % |
| s7 | qemu-startup | 902.8 | 0.4 % | 97.9 % | 1.0 % | 55.7 % | 3.6 % | 38.5 % |
| s8 | rstan-to-pystan | 925.0 | 33.1 % | 65.0 % | 1.3 % | 35.5 % | 7.6 % | 21.9 % |

Thermal (MEASURED, telemetry): throttled 98.6 % of the working samples (thermal 97.5 %), mean clock 1178 of 1410 MHz, mean 84.0 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 61.0 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 64.0 | 1.05 | decode_tokens / busy_s |
| no time with every agent in a tool | 62.6 | 1.03 | wall - idle_all_in_tool |
| no re-prefill | 65.7 | 1.08 | wall - re-prefill |
| no re-prefill and no GPU idle | 69.2 | 1.13 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 89.7 | 1.47 | wall - prefill |
| decode only at the measured rows per step | 96.4 | 1.58 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.54 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 85.4 | 1.40 | step/rows + 3.05 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 81.4 | 1.34 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 4.04 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 107.3 | 1.76 | step/rows + 3.05 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 102.3 | 1.68 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.55 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 121.8 | 2.00 | step/rows + 3.05 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 116.1 | 1.90 | the line above x busy_s / wall |
