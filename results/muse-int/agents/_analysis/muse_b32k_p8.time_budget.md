## muse_b32k_p8

wall 2061.8 s, GPU busy 1946.1 s (idle 5.6 %), 121493 generated + 507604 prefill tokens, 58.9 tok/s wall, 62.4 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1069.0 | 51.85 | MEASURED | pure_decode_step_s (24407 steps) |
| decode: decoding rows of mixed steps | 6.9 | 0.33 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 856.0 s MEASURED, 652 steps) |
| new prefill | 615.5 | 29.85 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 21.1 s MEASURED) |
| re-prefill after compaction | 254.8 | 12.36 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (180157 of 507604 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.08) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.0 | 0.29 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.430 s, whole-vocabulary reads 0.000 s, host sampling 0.795 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (121493 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.018 (stop conditions, latency records) + finish_s 0.001 (287 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.023 + post_history_s 0.016 (of it snapshot_copy_s 0.002) + post_rest_s 0.001; the five rows sum to post_step_s = 6.079 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 69.0 | 3.35 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 109.5 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.17 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 109.5 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 37.5 | 1.82 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 109.5 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 109.5 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2061.9 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1093.1 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1093.1, 'E2 pure-decode curve': 1141.1, 'E2 scaled by clock': 1498.7}; error +-202.8 s; rows rule (not used) 375.1 s; c = 1.680 ms per prompt token; telemetry check: 0.287 of samples work without emitting tokens (estimated prefill 42.2 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1211.5 s, model calls 10599.5 s, rebuilds 302.7 s, session queue 3.3 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 5.04 time-weighted (DERIVED), 4.84 per decode step (DERIVED); 77.6 ms per step; decode alone 42.9 ms per decode step and 112.9 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 24 | 0.1 | 21.1 | 1.1 |
| 1 | 4384 | 17.5 | 167.4 | 8.6 |
| 2-4 | 8186 | 32.6 | 657.4 | 33.8 |
| 5-8 | 12489 | 49.8 | 1100.2 | 56.5 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 309 | 0.14 | 0.09 | 0.09 | 3.62 | 2.38 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 288 | 2.51 | 3.62 | 7.55 | 15.77 | 14.42 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 25083 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1946.074 | 77.5854 | 99.68 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 103.523 | 4.1272 | 5.30 |  | 94060 | engine_enqueue_s (of it preparing uploads 0.328 s) |
| - of it: host waiting for the GPU to finish the step | 1842.464 | 73.4547 | 94.38 | 25063 | 19 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.430 | 0.1367 | 0.18 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.4297 (121493 calls); rows: greedy 0, candidates 121493, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.394 | 0.1353 | 0.17 | 25063 | 19859 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.795 | 0.0317 | 0.04 |  |  | host_sample_s 0.7952 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.033 | 0.0013 | 0.00 |  |  | callback_s 0.0138 (121493 on_token calls: agent budgets) + token_process_s 0.0183 (stop conditions, records) + finish_s 0.0014 (287 jobs) |
| scheduler (planning, accounts, histories) | 1.929 | 0.0769 | 0.10 |  |  | step_plan_s 0.107 (rotate_s 0.000, defrag_s 0.078, of it relocation_s 0.071) + post_account_s 0.023 + post_history_s 0.016 + post_rest_s 0.001 + rest of token_choice_s 1.781 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 9.1 | 10.9 |
| 2-4 | 28.7 | 30.6 |
| 5-8 | 62.2 | 58.4 |
| mean | 5.61 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | dna-assembly | 1740.4 | 0.8 % | 98.6 % | 0.5 % | 49.3 % | 2.2 % | 47.1 % |
| s2 | fix-ocaml-gc | 1503.0 | 21.3 % | 77.7 % | 0.9 % | 33.9 % | 8.9 % | 34.9 % |
| s3 | custom-memory-heap-crash | 1763.5 | 1.0 % | 97.2 % | 1.3 % | 48.7 % | 10.4 % | 38.1 % |
| s4 | install-windows-3.11 | 2020.8 | 21.2 % | 77.5 % | 1.0 % | 42.5 % | 4.6 % | 30.3 % |
| s5 | large-scale-text-editing | 1199.5 | 13.0 % | 85.7 % | 1.0 % | 39.3 % | 0.6 % | 45.7 % |
| s6 | mailman | 1774.7 | 1.1 % | 96.6 % | 1.6 % | 48.4 % | 14.7 % | 33.5 % |
| s7 | rstan-to-pystan | 1243.7 | 19.0 % | 79.4 % | 1.0 % | 34.7 % | 6.3 % | 38.3 % |
| s8 | qemu-startup | 914.6 | 2.0 % | 96.9 % | 0.8 % | 40.2 % | 8.2 % | 48.5 % |

Thermal (MEASURED, telemetry): throttled 98.9 % of the working samples (thermal 97.5 %), mean clock 1074 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 58.9 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 62.4 | 1.06 | decode_tokens / busy_s |
| no time with every agent in a tool | 61.0 | 1.03 | wall - idle_all_in_tool |
| no re-prefill | 67.2 | 1.14 | wall - re-prefill |
| no re-prefill and no GPU idle | 71.8 | 1.22 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 102.0 | 1.73 | wall - prefill |
| decode only at the measured rows per step | 112.9 | 1.92 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.63 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 73.5 | 1.25 | step/rows + 4.18 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 69.3 | 1.18 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 4.18 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 89.1 | 1.51 | step/rows + 4.18 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 84.1 | 1.43 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.75 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 98.9 | 1.68 | step/rows + 4.18 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 93.3 | 1.58 | the line above x busy_s / wall |
