## muse_p16

wall 2640.6 s, GPU busy 2585.3 s (idle 2.1 %), 188752 generated + 1113572 prefill tokens, 71.5 tok/s wall, 73.0 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 955.4 | 36.18 | MEASURED | pure_decode_step_s (21254 steps) |
| decode: decoding rows of mixed steps | 25.0 | 0.95 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 1620.5 s MEASURED, 1426 steps) |
| new prefill | 863.9 | 32.72 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 9.4 s MEASURED) |
| re-prefill after compaction | 740.9 | 28.06 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (565277 of 1113572 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.10) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.3 | 0.24 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.286 s, whole-vocabulary reads 0.000 s, host sampling 1.300 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (188752 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.030 (stop conditions, latency records) + finish_s 0.002 (542 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.023 + post_history_s 0.017 (of it snapshot_copy_s 0.000) + post_rest_s 0.001; the five rows sum to post_step_s = 6.384 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 6.2 | 0.23 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 48.8 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.14 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 48.8 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 39.6 | 1.50 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 48.8 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 48.8 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.02 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2640.5 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 529.8 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 529.8, 'E2 pure-decode curve': 1173.7, 'E2 scaled by clock': 1669.2}; error +-569.7 s; rows rule (not used) 373.8 s; c = 1.846 ms per prompt token; telemetry check: 0.373 of samples work without emitting tokens (estimated prefill 60.8 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 622.3 s, model calls 26973.7 s, rebuilds 1067.6 s, session queue 3.9 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 9.84 time-weighted (DERIVED), 8.30 per decode step (DERIVED); 113.9 ms per step; decode alone 43.2 ms per decode step and 192.5 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 9 | 0.0 | 9.4 | 0.4 |
| 1 | 1643 | 7.2 | 62.7 | 2.4 |
| 2-4 | 9973 | 44.0 | 719.4 | 27.8 |
| 5-8 | 1 | 0.0 | 0.8 | 0.0 |
| 9-16 | 11063 | 48.8 | 1793.0 | 69.4 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 656 | 0.24 | 0.09 | 1.73 | 1.73 | 2.11 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 552 | 2.36 | 3.62 | 7.55 | 15.77 | 30.76 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 22689 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 2585.289 | 113.9446 | 99.75 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 130.564 | 5.7545 | 5.04 |  | 215272 | engine_enqueue_s (of it preparing uploads 0.804 s) |
| - of it: host waiting for the GPU to finish the step | 2454.643 | 108.1865 | 94.71 | 22683 | 33 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.286 | 0.1448 | 0.13 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.2858 (188752 calls); rows: greedy 0, candidates 188752, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.237 | 0.1427 | 0.12 | 22683 | 34108 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 1.300 | 0.0573 | 0.05 |  |  | host_sample_s 1.2995 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.056 | 0.0025 | 0.00 |  |  | callback_s 0.0244 (188752 on_token calls: agent budgets) + token_process_s 0.0298 (stop conditions, records) + finish_s 0.0022 (542 jobs) |
| scheduler (planning, accounts, histories) | 1.883 | 0.0830 | 0.07 |  |  | step_plan_s 0.141 (rotate_s 0.001, defrag_s 0.103, of it relocation_s 0.096) + post_account_s 0.023 + post_history_s 0.017 + post_rest_s 0.001 + rest of token_choice_s 1.701 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 2.4 | 3.4 |
| 2-4 | 28.1 | 35.3 |
| 9-16 | 69.5 | 61.3 |
| mean | 10.86 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1801.1 | 0.7 % | 98.3 % | 1.0 % | 25.6 % | 6.1 % | 66.5 % |
| s10 | dna-assembly | 1800.6 | 0.8 % | 98.4 % | 0.6 % | 26.1 % | 2.3 % | 70.0 % |
| s11 | fix-ocaml-gc | 2519.1 | 0.6 % | 97.6 % | 1.7 % | 34.3 % | 11.8 % | 51.5 % |
| s12 | install-windows-3.11 | 2597.5 | 8.3 % | 90.7 % | 0.8 % | 33.3 % | 3.6 % | 53.7 % |
| s13 | mailman | 1800.6 | 1.0 % | 97.3 % | 1.3 % | 25.3 % | 7.0 % | 65.0 % |
| s14 | qemu-startup | 900.6 | 0.2 % | 98.9 % | 0.8 % | 24.1 % | 3.6 % | 71.1 % |
| s15 | large-scale-text-editing | 1200.4 | 3.3 % | 95.6 % | 0.8 % | 25.5 % | 0.8 % | 69.3 % |
| s16 | rstan-to-pystan | 1800.6 | 4.2 % | 93.4 % | 1.6 % | 24.8 % | 4.9 % | 63.8 % |
| s2 | dna-assembly | 1800.6 | 0.7 % | 98.4 % | 0.6 % | 26.3 % | 1.6 % | 70.5 % |
| s3 | fix-ocaml-gc | 2510.0 | 0.5 % | 95.6 % | 3.4 % | 34.4 % | 10.9 % | 50.2 % |
| s4 | large-scale-text-editing | 1200.4 | 4.7 % | 94.2 % | 0.8 % | 24.3 % | 0.4 % | 69.6 % |
| s5 | install-windows-3.11 | 2528.6 | 2.4 % | 95.8 % | 1.4 % | 34.2 % | 4.8 % | 56.9 % |
| s6 | mailman | 1800.6 | 1.0 % | 96.7 % | 1.9 % | 25.4 % | 7.3 % | 64.0 % |
| s7 | qemu-startup | 900.6 | 0.1 % | 98.6 % | 0.8 % | 24.3 % | 3.0 % | 71.4 % |
| s8 | rstan-to-pystan | 1800.6 | 3.1 % | 94.1 % | 2.3 % | 24.5 % | 6.9 % | 62.7 % |
| s9 | custom-memory-heap-crash | 1800.6 | 0.6 % | 97.8 % | 1.3 % | 25.8 % | 5.3 % | 66.7 % |

Thermal (MEASURED, telemetry): throttled 99.7 % of the working samples (thermal 98.8 %), mean clock 991 of 1410 MHz, mean 84.0 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 71.5 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 73.0 | 1.02 | decode_tokens / busy_s |
| no time with every agent in a tool | 71.6 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 99.4 | 1.39 | wall - re-prefill |
| no re-prefill and no GPU idle | 102.3 | 1.43 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 182.2 | 2.55 | wall - prefill |
| decode only at the measured rows per step | 192.5 | 2.69 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.17 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 66.9 | 0.94 | step/rows + 5.90 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 65.5 | 0.92 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.44 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 79.6 | 1.11 | step/rows + 5.90 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 77.9 | 1.09 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.74 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 87.3 | 1.22 | step/rows + 5.90 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 85.5 | 1.20 | the line above x busy_s / wall |
