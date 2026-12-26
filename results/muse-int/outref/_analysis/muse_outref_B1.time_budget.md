## muse_outref_B1

wall 2029.9 s, GPU busy 1762.5 s (idle 13.2 %), 119787 generated + 386033 prefill tokens, 59.0 tok/s wall, 68.0 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1093.8 | 53.89 | MEASURED | pure_decode_step_s (24689 steps) |
| decode: decoding rows of mixed steps | 6.1 | 0.30 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 658.5 s MEASURED, 571 steps) |
| new prefill | 470.7 | 23.19 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 10.2 s MEASURED) |
| re-prefill after compaction | 191.8 | 9.45 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (135969 of 386033 prompt rows) |
| scheduler: planning a step | 0.1 | 0.00 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.07) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.6 | 0.28 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.370 s, whole-vocabulary reads 0.000 s, host sampling 0.776 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (119787 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.019 (stop conditions, latency records) + finish_s 0.002 (334 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.020 + post_history_s 0.014 (of it snapshot_copy_s 0.001) + post_rest_s 0.002; the five rows sum to post_step_s = 5.706 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 236.1 | 11.63 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 261.6 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.18 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 261.6 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 22.5 | 1.11 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 261.6 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 261.6 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2029.8 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1195.4 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1195.4, 'E2 pure-decode curve': 1145.3, 'E2 scaled by clock': 1416.9}; error +-135.8 s; rows rule (not used) 416.5 s; c = 1.469 ms per prompt token; telemetry check: 0.205 of samples work without emitting tokens (estimated prefill 32.6 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1383.7 s, model calls 9334.9 s, rebuilds 199.7 s, session queue 3.2 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 4.96 time-weighted (DERIVED), 4.73 per decode step (DERIVED); 69.7 ms per step; decode alone 43.5 ms per decode step and 108.9 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 16 | 0.1 | 10.2 | 0.6 |
| 1 | 4570 | 18.1 | 222.4 | 12.6 |
| 2-4 | 7377 | 29.2 | 464.8 | 26.4 |
| 5-8 | 13313 | 52.7 | 1065.1 | 60.4 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 350 | 0.09 | 0.09 | 0.09 | 3.62 | 2.24 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 336 | 1.58 | 1.73 | 3.62 | 15.77 | 10.81 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 25276 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1762.486 | 69.7296 | 99.67 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 97.696 | 3.8652 | 5.52 |  | 75035 | engine_enqueue_s (of it preparing uploads 0.233 s) |
| - of it: host waiting for the GPU to finish the step | 1664.681 | 65.8601 | 94.14 | 25272 | 19 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.370 | 0.1333 | 0.19 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.3703 (119787 calls); rows: greedy 0, candidates 119787, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.334 | 0.1319 | 0.19 | 25272 | 19431 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.776 | 0.0307 | 0.04 |  |  | host_sample_s 0.7757 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.035 | 0.0014 | 0.00 |  |  | callback_s 0.0152 (119787 on_token calls: agent budgets) + token_process_s 0.0187 (stop conditions, records) + finish_s 0.0016 (334 jobs) |
| scheduler (planning, accounts, histories) | 1.623 | 0.0642 | 0.09 |  |  | step_plan_s 0.099 (rotate_s 0.001, defrag_s 0.068, of it relocation_s 0.063) + post_account_s 0.020 + post_history_s 0.014 + post_rest_s 0.002 + rest of token_choice_s 1.489 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 11.5 | 13.8 |
| 2-4 | 25.9 | 28.2 |
| 5-8 | 62.6 | 58.0 |
| mean | 5.42 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1204.0 | 1.2 % | 97.7 % | 0.9 % | 52.3 % | 7.3 % | 38.1 % |
| s2 | dna-assembly | 1554.8 | 2.2 % | 96.9 % | 0.5 % | 56.0 % | 1.3 % | 39.6 % |
| s3 | large-scale-text-editing | 1199.5 | 10.0 % | 88.4 % | 1.0 % | 47.3 % | 0.9 % | 40.2 % |
| s4 | fix-ocaml-gc | 1212.9 | 27.0 % | 71.7 % | 0.9 % | 36.1 % | 7.9 % | 27.6 % |
| s5 | install-windows-3.11 | 2003.8 | 28.6 % | 70.3 % | 0.8 % | 43.5 % | 3.1 % | 23.7 % |
| s6 | rstan-to-pystan | 1314.1 | 22.1 % | 76.3 % | 1.2 % | 40.4 % | 3.9 % | 31.9 % |
| s7 | qemu-startup | 901.5 | 0.5 % | 98.2 % | 0.9 % | 48.3 % | 7.2 % | 42.7 % |
| s8 | mailman | 1566.2 | 1.2 % | 97.2 % | 1.3 % | 55.6 % | 17.3 % | 24.3 % |

Thermal (MEASURED, telemetry): throttled 91.3 % of the working samples (thermal 89.9 %), mean clock 1140 of 1410 MHz, mean 83.6 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 59.0 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 68.0 | 1.15 | decode_tokens / busy_s |
| no time with every agent in a tool | 66.8 | 1.13 | wall - idle_all_in_tool |
| no re-prefill | 65.2 | 1.10 | wall - re-prefill |
| no re-prefill and no GPU idle | 76.3 | 1.29 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 87.6 | 1.48 | wall - prefill |
| decode only at the measured rows per step | 108.9 | 1.85 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.63 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 83.5 | 1.41 | step/rows + 3.22 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 72.5 | 1.23 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 4.17 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 104.2 | 1.77 | step/rows + 3.22 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 90.5 | 1.53 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.74 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 117.9 | 2.00 | step/rows + 3.22 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 102.3 | 1.73 | the line above x busy_s / wall |
