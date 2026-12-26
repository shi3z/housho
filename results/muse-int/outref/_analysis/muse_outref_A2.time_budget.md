## muse_outref_A2

wall 1727.5 s, GPU busy 1679.7 s (idle 2.8 %), 109386 generated + 350394 prefill tokens, 63.3 tok/s wall, 65.1 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1041.8 | 60.31 | MEASURED | pure_decode_step_s (23048 steps) |
| decode: decoding rows of mixed steps | 5.1 | 0.30 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 611.0 s MEASURED, 494 steps) |
| new prefill | 505.5 | 29.26 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 26.8 s MEASURED) |
| re-prefill after compaction | 127.3 | 7.37 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (88681 of 350394 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.08) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.2 | 0.30 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.150 s, whole-vocabulary reads 0.000 s, host sampling 0.694 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (109386 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.017 (stop conditions, latency records) + finish_s 0.001 (259 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.020 + post_history_s 0.013 (of it snapshot_copy_s 0.001) + post_rest_s 0.001; the five rows sum to post_step_s = 5.220 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 3.0 | 0.18 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 42.4 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.21 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 42.4 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 36.3 | 2.10 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 42.4 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 42.4 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1727.4 | 99.99 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1151.3 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1151.3, 'E2 pure-decode curve': 1063.5, 'E2 scaled by clock': 1316.7}; error +-126.6 s; rows rule (not used) 398.9 s; c = 1.508 ms per prompt token; telemetry check: 0.249 of samples work without emitting tokens (estimated prefill 36.6 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1029.6 s, model calls 8538.3 s, rebuilds 133.7 s, session queue 2.7 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 4.69 time-weighted (DERIVED), 4.64 per decode step (DERIVED); 71.3 ms per step; decode alone 44.5 ms per decode step and 104.5 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 16 | 0.1 | 26.9 | 1.6 |
| 1 | 3492 | 14.8 | 194.4 | 11.6 |
| 2-4 | 8281 | 35.1 | 534.9 | 31.8 |
| 5-8 | 11769 | 50.0 | 923.6 | 55.0 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 269 | 0.12 | 0.09 | 0.09 | 1.73 | 2.88 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 261 | 2.21 | 1.73 | 7.55 | 15.77 | 12.31 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 23558 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1679.712 | 71.3011 | 99.68 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 92.427 | 3.9234 | 5.49 |  | 73186 | engine_enqueue_s (of it preparing uploads 0.210 s) |
| - of it: host waiting for the GPU to finish the step | 1587.180 | 67.3733 | 94.19 | 23547 | 19 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.150 | 0.1337 | 0.19 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.1503 (109386 calls); rows: greedy 0, candidates 109386, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.116 | 0.1323 | 0.18 | 23547 | 19037 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.694 | 0.0295 | 0.04 |  |  | host_sample_s 0.6938 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.032 | 0.0013 | 0.00 |  |  | callback_s 0.0133 (109386 on_token calls: agent budgets) + token_process_s 0.0172 (stop conditions, records) + finish_s 0.0013 (259 jobs) |
| scheduler (planning, accounts, histories) | 1.452 | 0.0617 | 0.09 |  |  | step_plan_s 0.108 (rotate_s 0.000, defrag_s 0.079, of it relocation_s 0.074) + post_account_s 0.020 + post_history_s 0.013 + post_rest_s 0.001 + rest of token_choice_s 1.311 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 9.8 | 11.6 |
| 2-4 | 32.8 | 35.7 |
| 5-8 | 57.3 | 52.7 |
| mean | 5.17 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 911.4 | 2.5 % | 95.4 % | 1.5 % | 52.3 % | 7.6 % | 35.5 % |
| s2 | dna-assembly | 1527.4 | 1.1 % | 98.3 % | 0.6 % | 58.2 % | 2.9 % | 37.2 % |
| s3 | fix-ocaml-gc | 1011.0 | 29.5 % | 68.7 % | 1.5 % | 35.1 % | 7.1 % | 26.5 % |
| s4 | install-windows-3.11 | 1687.5 | 11.6 % | 86.7 % | 1.4 % | 52.7 % | 10.9 % | 23.0 % |
| s5 | large-scale-text-editing | 1199.5 | 3.5 % | 95.3 % | 0.9 % | 53.0 % | 1.1 % | 41.2 % |
| s6 | mailman | 1479.1 | 13.4 % | 85.0 % | 1.2 % | 49.1 % | 9.3 % | 26.5 % |
| s7 | qemu-startup | 899.6 | 0.6 % | 98.1 % | 0.9 % | 53.6 % | 5.2 % | 39.3 % |
| s8 | rstan-to-pystan | 1019.7 | 24.5 % | 73.8 % | 1.0 % | 40.1 % | 6.2 % | 27.5 % |

Thermal (MEASURED, telemetry): throttled 99.1 % of the working samples (thermal 97.9 %), mean clock 1139 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 63.3 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 65.1 | 1.03 | decode_tokens / busy_s |
| no time with every agent in a tool | 63.4 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 68.4 | 1.08 | wall - re-prefill |
| no re-prefill and no GPU idle | 70.5 | 1.11 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 99.9 | 1.58 | wall - prefill |
| decode only at the measured rows per step | 104.5 | 1.65 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.45 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 81.7 | 1.29 | step/rows + 3.20 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 79.5 | 1.26 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.89 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 101.6 | 1.60 | step/rows + 3.20 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 98.7 | 1.56 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.35 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 114.4 | 1.81 | step/rows + 3.20 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 111.3 | 1.76 | the line above x busy_s / wall |
