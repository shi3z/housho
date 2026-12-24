## muse_stall_B1

wall 1932.9 s, GPU busy 1693.7 s (idle 12.4 %), 115629 generated + 315162 prefill tokens, 59.8 tok/s wall, 68.3 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1087.1 | 56.24 | MEASURED | pure_decode_step_s (22103 steps) |
| decode: decoding rows of mixed steps | 4.9 | 0.25 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 599.1 s MEASURED, 461 steps) |
| new prefill | 523.4 | 27.08 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 7.4 s MEASURED) |
| re-prefill after compaction | 78.3 | 4.05 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (53780 of 315162 prompt rows) |
| scheduler: planning a step | 0.2 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.16) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.1 | 0.31 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.043 s, whole-vocabulary reads 0.000 s, host sampling 0.804 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (115629 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.021 (stop conditions, latency records) + finish_s 0.002 (267 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.027 + post_history_s 0.016 (of it snapshot_copy_s 0.000) + post_rest_s 0.002; the five rows sum to post_step_s = 6.168 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 3.0 | 0.15 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 232.9 s MEASURED) |
| GPU idle, no job: before the first step | 4.4 | 0.23 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 232.9 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 226.0 | 11.69 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 232.9 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 232.9 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1932.9 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1225.1 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1225.1, 'E2 pure-decode curve': 1038.6, 'E2 scaled by clock': 1246.5}; error +-103.9 s; rows rule (not used) 453.8 s; c = 1.487 ms per prompt token; telemetry check: 0.207 of samples work without emitting tokens (estimated prefill 31.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1341.2 s, model calls 9147.2 s, rebuilds 80.0 s, session queue 1.8 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 5.03 time-weighted (DERIVED), 5.11 per decode step (DERIVED); 75.0 ms per step; decode alone 48.4 ms per decode step and 105.9 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 8 | 0.0 | 7.5 | 0.4 |
| 1 | 1618 | 7.2 | 77.1 | 4.5 |
| 2-4 | 7755 | 34.4 | 582.4 | 34.4 |
| 5-8 | 13191 | 58.4 | 1026.8 | 60.6 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 273 | 0.08 | 0.09 | 0.09 | 1.73 | 2.01 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 269 | 2.10 | 1.73 | 7.55 | 15.77 | 11.55 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 22572 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1693.667 | 75.0340 | 99.63 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 94.678 | 4.1945 | 5.57 |  | 71563 | engine_enqueue_s (of it preparing uploads 0.407 s) |
| - of it: host waiting for the GPU to finish the step | 1598.883 | 70.8348 | 94.05 | 22567 | 20 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.043 | 0.1348 | 0.18 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.0433 (115629 calls); rows: greedy 0, candidates 115629, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.004 | 0.1331 | 0.18 | 22567 | 21003 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.804 | 0.0356 | 0.05 |  |  | host_sample_s 0.8036 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.039 | 0.0017 | 0.00 |  |  | callback_s 0.0163 (115629 on_token calls: agent budgets) + token_process_s 0.0208 (stop conditions, records) + finish_s 0.0018 (267 jobs) |
| scheduler (planning, accounts, histories) | 2.481 | 0.1099 | 0.15 |  |  | step_plan_s 0.198 (rotate_s 0.001, defrag_s 0.164, of it relocation_s 0.155) + post_account_s 0.027 + post_history_s 0.016 + post_rest_s 0.002 + rest of token_choice_s 2.238 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 4.0 | 4.8 |
| 2-4 | 31.9 | 34.4 |
| 5-8 | 64.1 | 60.7 |
| mean | 5.45 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 530.0 | 1.9 % | 97.0 % | 0.9 % | 59.7 % | 7.0 % | 30.3 % |
| s2 | fix-ocaml-gc | 1620.6 | 26.7 % | 71.4 % | 1.2 % | 43.1 % | 8.5 % | 19.9 % |
| s3 | dna-assembly | 1588.5 | 1.1 % | 98.2 % | 0.6 % | 60.9 % | 2.0 % | 35.2 % |
| s4 | large-scale-text-editing | 1199.7 | 32.8 % | 66.0 % | 0.8 % | 40.4 % | 0.7 % | 24.9 % |
| s5 | install-windows-3.11 | 1702.5 | 9.2 % | 89.7 % | 0.8 % | 56.9 % | 6.1 % | 26.8 % |
| s6 | rstan-to-pystan | 1427.5 | 19.6 % | 79.0 % | 1.0 % | 47.8 % | 4.2 % | 27.0 % |
| s7 | mailman | 1634.4 | 3.0 % | 95.7 % | 1.0 % | 59.2 % | 10.3 % | 26.2 % |
| s8 | qemu-startup | 903.4 | 0.3 % | 98.7 % | 0.7 % | 56.6 % | 6.0 % | 36.1 % |

Thermal (MEASURED, telemetry): throttled 99.1 % of the working samples (thermal 98.0 %), mean clock 1175 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 59.8 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 68.3 | 1.14 | decode_tokens / busy_s |
| no time with every agent in a tool | 59.9 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 62.3 | 1.04 | wall - re-prefill |
| no re-prefill and no GPU idle | 71.6 | 1.20 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 86.9 | 1.45 | wall - prefill |
| decode only at the measured rows per step | 105.9 | 1.77 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.59 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 85.8 | 1.43 | step/rows + 2.73 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 75.2 | 1.26 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 4.11 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 107.9 | 1.80 | step/rows + 2.73 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 94.6 | 1.58 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.66 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 122.6 | 2.05 | step/rows + 2.73 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 107.4 | 1.80 | the line above x busy_s / wall |
