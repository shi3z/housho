## muse_stall_A2

wall 1883.5 s, GPU busy 1844.1 s (idle 2.1 %), 118440 generated + 378207 prefill tokens, 62.9 tok/s wall, 64.2 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1120.0 | 59.46 | MEASURED | pure_decode_step_s (23652 steps) |
| decode: decoding rows of mixed steps | 6.2 | 0.33 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 704.5 s MEASURED, 529 steps) |
| new prefill | 571.1 | 30.32 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 19.6 s MEASURED) |
| re-prefill after compaction | 146.8 | 7.79 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (96853 of 378207 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.09) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.6 | 0.30 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.300 s, whole-vocabulary reads 0.000 s, host sampling 0.775 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (118440 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.017 (stop conditions, latency records) + finish_s 0.001 (279 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.018 + post_history_s 0.014 (of it snapshot_copy_s 0.001) + post_rest_s 0.001; the five rows sum to post_step_s = 5.676 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 0.9 | 0.05 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 33.6 s MEASURED) |
| GPU idle, no job: before the first step | 3.8 | 0.20 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 33.6 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 29.4 | 1.56 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 33.6 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 33.6 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1883.4 | 99.99 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1220.0 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1220.0, 'E2 pure-decode curve': 1103.2, 'E2 scaled by clock': 1419.9}; error +-158.3 s; rows rule (not used) 439.0 s; c = 1.650 ms per prompt token; telemetry check: 0.261 of samples work without emitting tokens (estimated prefill 38.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1183.8 s, model calls 10051.5 s, rebuilds 159.8 s, session queue 2.9 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 5.06 time-weighted (DERIVED), 4.89 per decode step (DERIVED); 76.2 ms per step; decode alone 46.6 ms per decode step and 105.2 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 15 | 0.1 | 19.6 | 1.1 |
| 1 | 3001 | 12.4 | 161.3 | 8.7 |
| 2-4 | 8062 | 33.3 | 543.2 | 29.5 |
| 5-8 | 13118 | 54.2 | 1120.0 | 60.7 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 291 | 0.12 | 0.09 | 0.09 | 3.62 | 3.05 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 281 | 2.30 | 1.73 | 7.55 | 15.77 | 13.69 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 24196 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1844.093 | 76.2148 | 99.69 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 100.263 | 4.1438 | 5.42 |  | 76970 | engine_enqueue_s (of it preparing uploads 0.313 s) |
| - of it: host waiting for the GPU to finish the step | 1743.751 | 72.0677 | 94.26 | 24186 | 20 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.300 | 0.1364 | 0.18 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.2998 (118440 calls); rows: greedy 0, candidates 118440, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.264 | 0.1349 | 0.18 | 24186 | 20070 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.775 | 0.0320 | 0.04 |  |  | host_sample_s 0.7752 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.031 | 0.0013 | 0.00 |  |  | callback_s 0.0127 (118440 on_token calls: agent budgets) + token_process_s 0.0174 (stop conditions, records) + finish_s 0.0013 (279 jobs) |
| scheduler (planning, accounts, histories) | 1.681 | 0.0695 | 0.09 |  |  | step_plan_s 0.111 (rotate_s 0.001, defrag_s 0.086, of it relocation_s 0.079) + post_account_s 0.018 + post_history_s 0.014 + post_rest_s 0.001 + rest of token_choice_s 1.537 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 7.6 | 9.1 |
| 2-4 | 26.9 | 29.4 |
| 5-8 | 65.5 | 61.4 |
| mean | 5.54 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1475.5 | 1.2 % | 97.8 % | 0.7 % | 52.0 % | 8.6 % | 37.2 % |
| s2 | dna-assembly | 1654.8 | 0.8 % | 98.5 % | 0.6 % | 56.3 % | 3.0 % | 39.3 % |
| s3 | fix-ocaml-gc | 1537.9 | 21.8 % | 76.1 % | 1.6 % | 39.7 % | 8.8 % | 27.7 % |
| s4 | install-windows-3.11 | 1850.3 | 13.3 % | 85.7 % | 0.7 % | 50.3 % | 6.8 % | 28.6 % |
| s5 | large-scale-text-editing | 1199.6 | 12.1 % | 86.7 % | 0.7 % | 43.2 % | 1.0 % | 42.5 % |
| s6 | mailman | 1802.4 | 9.6 % | 88.7 % | 1.2 % | 50.7 % | 8.7 % | 29.3 % |
| s7 | qemu-startup | 901.3 | 0.7 % | 97.7 % | 1.0 % | 50.4 % | 4.4 % | 43.0 % |
| s8 | rstan-to-pystan | 1016.6 | 24.2 % | 73.8 % | 1.4 % | 38.5 % | 7.1 % | 28.2 % |

Thermal (MEASURED, telemetry): throttled 99.3 % of the working samples (thermal 98.2 %), mean clock 1096 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 62.9 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 64.2 | 1.02 | decode_tokens / busy_s |
| no time with every agent in a tool | 62.9 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 68.2 | 1.08 | wall - re-prefill |
| no re-prefill and no GPU idle | 69.8 | 1.11 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 101.6 | 1.62 | wall - prefill |
| decode only at the measured rows per step | 105.2 | 1.67 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.47 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 79.9 | 1.27 | step/rows + 3.19 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 78.3 | 1.24 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.91 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 98.8 | 1.57 | step/rows + 3.19 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 96.7 | 1.54 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.38 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 110.9 | 1.76 | step/rows + 3.19 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 108.6 | 1.73 | the line above x busy_s / wall |
