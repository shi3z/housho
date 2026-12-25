## muse_p8

wall 1924.8 s, GPU busy 1829.9 s (idle 4.9 %), 130484 generated + 656394 prefill tokens, 67.8 tok/s wall, 71.3 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 854.0 | 44.37 | MEASURED | pure_decode_step_s (21223 steps) |
| decode: decoding rows of mixed steps | 8.5 | 0.44 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 965.3 s MEASURED, 867 steps) |
| new prefill | 478.2 | 24.85 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 10.7 s MEASURED) |
| re-prefill after compaction | 489.2 | 25.42 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (357107 of 656394 prompt rows) |
| scheduler: planning a step | 0.1 | 0.00 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.06) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.8 | 0.30 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.123 s, whole-vocabulary reads 0.000 s, host sampling 0.889 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (130484 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.018 (stop conditions, latency records) + finish_s 0.002 (350 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.021 + post_history_s 0.013 (of it snapshot_copy_s 0.000) + post_rest_s 0.001; the five rows sum to post_step_s = 5.851 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 0.4 | 0.02 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 88.9 s MEASURED) |
| GPU idle, no job: before the first step | 3.5 | 0.18 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 88.9 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 85.5 | 4.44 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 88.9 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 88.9 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1924.7 | 99.99 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 786.4 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 786.4, 'E2 pure-decode curve': 1047.7, 'E2 scaled by clock': 1455.3}; error +-334.5 s; rows rule (not used) 302.8 s; c = 1.590 ms per prompt token; telemetry check: 0.314 of samples work without emitting tokens (estimated prefill 50.3 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 712.7 s, model calls 10838.1 s, rebuilds 567.7 s, session queue 3.1 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 5.55 time-weighted (DERIVED), 5.89 per decode step (DERIVED); 82.8 ms per step; decode alone 39.0 ms per decode step and 151.3 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 11 | 0.1 | 10.7 | 0.6 |
| 1 | 825 | 3.7 | 33.3 | 1.8 |
| 2-4 | 2208 | 10.0 | 309.4 | 16.9 |
| 5-8 | 19057 | 86.2 | 1476.6 | 80.7 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 412 | 0.15 | 0.04 | 0.40 | 1.73 | 1.83 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 351 | 1.71 | 1.73 | 7.55 | 15.77 | 9.47 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 22101 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1829.949 | 82.7994 | 99.68 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 98.131 | 4.4401 | 5.35 |  | 133526 | engine_enqueue_s (of it preparing uploads 1.198 s) |
| - of it: host waiting for the GPU to finish the step | 1731.748 | 78.3561 | 94.33 | 22095 | 24 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.123 | 0.1413 | 0.17 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.1228 (130484 calls); rows: greedy 0, candidates 130484, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.085 | 0.1396 | 0.17 | 22095 | 24206 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.888 | 0.0402 | 0.05 |  |  | host_sample_s 0.8885 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.033 | 0.0015 | 0.00 |  |  | callback_s 0.0130 (130484 on_token calls: agent budgets) + token_process_s 0.0183 (stop conditions, records) + finish_s 0.0016 (350 jobs) |
| scheduler (planning, accounts, histories) | 1.899 | 0.0859 | 0.10 |  |  | step_plan_s 0.092 (rotate_s 0.001, defrag_s 0.065, of it relocation_s 0.059) + post_account_s 0.021 + post_history_s 0.013 + post_rest_s 0.001 + rest of token_choice_s 1.772 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 1.9 | 2.3 |
| 2-4 | 7.8 | 8.7 |
| 5-8 | 90.3 | 89.0 |
| mean | 6.23 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1661.8 | 1.0 % | 97.8 % | 1.1 % | 44.8 % | 6.1 % | 46.8 % |
| s2 | dna-assembly | 1723.6 | 0.8 % | 98.5 % | 0.6 % | 45.3 % | 2.4 % | 50.9 % |
| s3 | fix-ocaml-gc | 1835.8 | 8.3 % | 89.5 % | 2.1 % | 42.5 % | 15.4 % | 31.5 % |
| s4 | large-scale-text-editing | 662.9 | 3.7 % | 95.6 % | 0.5 % | 39.9 % | 1.5 % | 54.3 % |
| s5 | install-windows-3.11 | 1801.6 | 3.7 % | 93.9 % | 1.8 % | 43.3 % | 5.7 % | 44.9 % |
| s6 | rstan-to-pystan | 1799.9 | 19.7 % | 78.5 % | 1.6 % | 34.6 % | 9.3 % | 34.5 % |
| s7 | qemu-startup | 899.6 | 6.5 % | 92.3 % | 1.0 % | 37.7 % | 7.2 % | 47.3 % |
| s8 | mailman | 1761.9 | 1.6 % | 96.9 % | 1.3 % | 44.3 % | 11.2 % | 41.4 % |

Thermal (MEASURED, telemetry): throttled 99.3 % of the working samples (thermal 98.3 %), mean clock 1015 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 67.8 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 71.3 | 1.05 | decode_tokens / busy_s |
| no time with every agent in a tool | 67.8 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 90.9 | 1.34 | wall - re-prefill |
| no re-prefill and no GPU idle | 97.3 | 1.44 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 136.3 | 2.01 | wall - prefill |
| decode only at the measured rows per step | 151.3 | 2.23 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.29 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 72.1 | 1.06 | step/rows + 5.03 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 68.6 | 1.01 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.63 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 87.1 | 1.29 | step/rows + 5.03 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 82.8 | 1.22 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.00 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 96.5 | 1.42 | step/rows + 5.03 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 91.7 | 1.35 | the line above x busy_s / wall |
