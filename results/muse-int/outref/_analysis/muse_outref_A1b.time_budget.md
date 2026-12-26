## muse_outref_A1b

wall 1836.0 s, GPU busy 1732.9 s (idle 5.6 %), 109772 generated + 367983 prefill tokens, 59.8 tok/s wall, 63.3 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1111.7 | 60.55 | MEASURED | pure_decode_step_s (26433 steps) |
| decode: decoding rows of mixed steps | 5.3 | 0.29 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 556.9 s MEASURED, 478 steps) |
| new prefill | 457.0 | 24.89 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 64.3 s MEASURED) |
| re-prefill after compaction | 158.9 | 8.65 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (116948 of 367983 prompt rows) |
| scheduler: planning a step | 0.1 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.08) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 5.6 | 0.31 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.593 s, whole-vocabulary reads 0.000 s, host sampling 0.706 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (109772 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.018 (stop conditions, latency records) + finish_s 0.001 (268 jobs ended) |
| after decode: accounts, histories, snapshots | 0.0 | 0.00 | MEASURED | post_account_s 0.023 + post_history_s 0.014 (of it snapshot_copy_s 0.001) + post_rest_s 0.001; the five rows sum to post_step_s = 5.724 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 60.6 | 3.30 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 97.3 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.20 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 97.3 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 33.6 | 1.83 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 97.3 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 97.3 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.03 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 1835.9 | 99.99 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1220.3 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1220.3, 'E2 pure-decode curve': 1188.3, 'E2 scaled by clock': 1461.9}; error +-136.8 s; rows rule (not used) 397.4 s; c = 1.393 ms per prompt token; telemetry check: 0.220 of samples work without emitting tokens (estimated prefill 33.5 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1447.7 s, model calls 8544.7 s, rebuilds 162.9 s, session queue 3.4 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 4.60 time-weighted (DERIVED), 4.07 per decode step (DERIVED); 64.3 ms per step; decode alone 41.5 ms per decode step and 98.3 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 60 | 0.2 | 64.3 | 3.7 |
| 1 | 8576 | 31.8 | 340.3 | 19.6 |
| 2-4 | 6405 | 23.8 | 328.0 | 18.9 |
| 5-8 | 11930 | 44.2 | 1000.4 | 57.7 |
| 9-16 | 0 | 0.0 | 0.0 | 0.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 281 | 0.08 | 0.09 | 0.09 | 1.73 | 2.12 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 269 | 1.88 | 1.73 | 7.55 | 7.55 | 7.52 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 26971 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 1732.934 | 64.2517 | 99.66 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 97.040 | 3.5979 | 5.58 |  | 66425 | engine_enqueue_s (of it preparing uploads 0.225 s) |
| - of it: host waiting for the GPU to finish the step | 1635.774 | 60.6494 | 94.08 | 26931 | 16 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.593 | 0.1332 | 0.21 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.5932 (109772 calls); rows: greedy 0, candidates 109772, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.558 | 0.1319 | 0.20 | 26931 | 16687 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 0.706 | 0.0262 | 0.04 |  |  | host_sample_s 0.7059 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.035 | 0.0013 | 0.00 |  |  | callback_s 0.0155 (109772 on_token calls: agent budgets) + token_process_s 0.0183 (stop conditions, records) + finish_s 0.0015 (268 jobs) |
| scheduler (planning, accounts, histories) | 1.499 | 0.0556 | 0.09 |  |  | step_plan_s 0.109 (rotate_s 0.001, defrag_s 0.076, of it relocation_s 0.070) + post_account_s 0.023 + post_history_s 0.014 + post_rest_s 0.001 + rest of token_choice_s 1.350 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 21.4 | 25.0 |
| 2-4 | 19.6 | 21.4 |
| 5-8 | 59.0 | 53.6 |
| mean | 5.04 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1032.3 | 1.3 % | 96.9 % | 1.1 % | 47.3 % | 6.5 % | 43.1 % |
| s2 | dna-assembly | 1437.0 | 1.0 % | 98.2 % | 0.5 % | 57.8 % | 3.2 % | 37.2 % |
| s3 | install-windows-3.11 | 1798.9 | 24.1 % | 74.3 % | 1.0 % | 46.1 % | 7.6 % | 20.5 % |
| s4 | fix-ocaml-gc | 1155.5 | 30.9 % | 68.4 % | 0.5 % | 32.2 % | 6.5 % | 29.6 % |
| s5 | large-scale-text-editing | 1201.8 | 10.4 % | 88.6 % | 0.5 % | 44.3 % | 1.0 % | 43.3 % |
| s6 | mailman | 1399.6 | 9.9 % | 88.9 % | 0.9 % | 47.0 % | 9.3 % | 32.6 % |
| s7 | qemu-startup | 914.0 | 10.3 % | 88.8 % | 0.7 % | 40.7 % | 6.2 % | 41.9 % |
| s8 | rstan-to-pystan | 1262.3 | 21.6 % | 76.2 % | 1.5 % | 37.4 % | 7.3 % | 31.5 % |

Thermal (MEASURED, telemetry): throttled 99.2 % of the working samples (thermal 97.6 %), mean clock 1146 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 59.8 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 63.3 | 1.06 | decode_tokens / busy_s |
| no time with every agent in a tool | 61.8 | 1.03 | wall - idle_all_in_tool |
| no re-prefill | 65.5 | 1.09 | wall - re-prefill |
| no re-prefill and no GPU idle | 69.7 | 1.17 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 90.0 | 1.50 | wall - prefill |
| decode only at the measured rows per step | 98.3 | 1.64 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.59 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 82.9 | 1.39 | step/rows + 3.35 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 78.3 | 1.31 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 4.12 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 103.4 | 1.73 | step/rows + 3.35 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 97.6 | 1.63 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.66 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 116.8 | 1.95 | step/rows + 3.35 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 110.2 | 1.84 | the line above x busy_s / wall |
