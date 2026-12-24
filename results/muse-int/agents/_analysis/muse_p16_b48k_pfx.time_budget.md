## muse_p16_b48k_pfx

wall 2559.4 s, GPU busy 2376.2 s (idle 7.2 %), 189458 generated + 684051 prefill tokens, 74.0 tok/s wall, 79.7 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1156.1 | 45.17 | MEASURED | pure_decode_step_s (22326 steps) |
| decode: decoding rows of mixed steps | 19.3 | 0.75 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 1196.3 s MEASURED, 893 steps) |
| new prefill | 925.0 | 36.14 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 23.7 s MEASURED) |
| re-prefill after compaction | 275.9 | 10.78 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (193777 of 684051 prompt rows) |
| scheduler: planning a step | 0.2 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.13) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.1 | 0.24 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.339 s, whole-vocabulary reads 0.000 s, host sampling 1.349 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (189458 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.035 (stop conditions, latency records) + finish_s 0.002 (452 jobs ended) |
| after decode: accounts, histories, snapshots | 0.1 | 0.00 | MEASURED | post_account_s 0.033 + post_history_s 0.022 (of it snapshot_copy_s 0.002) + post_rest_s 0.001; the five rows sum to post_step_s = 6.245 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 22.0 | 0.86 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 176.7 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.14 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 176.7 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 151.6 | 5.92 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 176.7 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 176.7 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.02 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.0 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2559.4 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1072.0 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1072.0, 'E2 pure-decode curve': 1195.0, 'E2 scaled by clock': 1585.1}; error +-256.6 s; rows rule (not used) 514.4 s; c = 1.907 ms per prompt token; telemetry check: 0.318 of samples work without emitting tokens (estimated prefill 46.9 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1582.3 s, model calls 25299.5 s, rebuilds 369.4 s, session queue 3.9 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 9.95 time-weighted (DERIVED), 8.14 per decode step (DERIVED); 102.3 ms per step; decode alone 50.6 ms per decode step and 161.2 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 17 | 0.1 | 23.7 | 1.0 |
| 1 | 3593 | 15.5 | 212.5 | 8.9 |
| 2-4 | 6595 | 28.4 | 348.0 | 14.6 |
| 5-8 | 419 | 1.8 | 88.8 | 3.7 |
| 9-16 | 12612 | 54.3 | 1703.2 | 71.7 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 482 | 0.22 | 0.09 | 0.83 | 3.62 | 2.64 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 462 | 3.20 | 3.62 | 7.55 | 15.77 | 19.12 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 23236 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 2376.188 | 102.2632 | 99.73 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 119.585 | 5.1465 | 5.02 |  | 140976 | engine_enqueue_s (of it preparing uploads 0.451 s) |
| - of it: host waiting for the GPU to finish the step | 2256.434 | 97.1094 | 94.70 | 23225 | 33 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.339 | 0.1437 | 0.14 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.3390 (189458 calls); rows: greedy 0, candidates 189458, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.282 | 0.1413 | 0.14 | 23225 | 33430 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 1.349 | 0.0580 | 0.06 |  |  | host_sample_s 1.3486 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.069 | 0.0030 | 0.00 |  |  | callback_s 0.0320 (189458 on_token calls: agent budgets) + token_process_s 0.0349 (stop conditions, records) + finish_s 0.0019 (452 jobs) |
| scheduler (planning, accounts, histories) | 1.666 | 0.0717 | 0.07 |  |  | step_plan_s 0.177 (rotate_s 0.001, defrag_s 0.129, of it relocation_s 0.120) + post_account_s 0.033 + post_history_s 0.022 + post_rest_s 0.001 + rest of token_choice_s 1.432 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 6.2 | 8.7 |
| 2-4 | 18.3 | 24.1 |
| 5-8 | 0.8 | 0.8 |
| 9-16 | 74.8 | 66.4 |
| mean | 10.82 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | dna-assembly | 1800.0 | 0.7 % | 98.8 % | 0.4 % | 36.4 % | 0.8 % | 61.6 % |
| s10 | dna-assembly | 1799.8 | 0.8 % | 98.4 % | 0.5 % | 36.3 % | 1.3 % | 60.8 % |
| s11 | large-scale-text-editing | 1201.1 | 7.0 % | 91.7 % | 0.9 % | 31.8 % | 0.4 % | 59.4 % |
| s12 | install-windows-3.11 | 2404.1 | 10.1 % | 88.0 % | 1.4 % | 42.1 % | 4.9 % | 41.0 % |
| s13 | fix-ocaml-gc | 2226.5 | 15.4 % | 83.7 % | 0.7 % | 30.3 % | 6.1 % | 47.3 % |
| s14 | mailman | 1799.9 | 2.9 % | 94.9 % | 1.6 % | 34.5 % | 5.4 % | 55.0 % |
| s15 | rstan-to-pystan | 1799.9 | 3.8 % | 93.6 % | 1.6 % | 34.3 % | 5.3 % | 54.0 % |
| s16 | qemu-startup | 901.9 | 0.3 % | 98.7 % | 0.8 % | 33.5 % | 3.5 % | 61.7 % |
| s2 | custom-memory-heap-crash | 1800.0 | 0.7 % | 98.3 % | 0.8 % | 35.7 % | 6.0 % | 56.7 % |
| s3 | fix-ocaml-gc | 2194.3 | 15.8 % | 82.9 % | 1.0 % | 30.4 % | 6.1 % | 46.4 % |
| s4 | install-windows-3.11 | 2335.6 | 6.5 % | 91.6 % | 1.3 % | 43.3 % | 4.7 % | 43.5 % |
| s5 | mailman | 1799.6 | 0.5 % | 97.8 % | 1.3 % | 35.7 % | 8.5 % | 53.6 % |
| s6 | large-scale-text-editing | 1201.1 | 3.4 % | 95.8 % | 0.6 % | 33.0 % | 0.5 % | 62.3 % |
| s7 | qemu-startup | 901.9 | 0.1 % | 98.4 % | 1.1 % | 33.8 % | 2.7 % | 61.9 % |
| s8 | rstan-to-pystan | 1799.8 | 10.3 % | 88.0 % | 1.1 % | 30.8 % | 4.7 % | 52.5 % |
| s9 | custom-memory-heap-crash | 1400.2 | 1.0 % | 96.6 % | 1.9 % | 32.4 % | 4.4 % | 59.9 % |

Thermal (MEASURED, telemetry): throttled 99.8 % of the working samples (thermal 98.7 %), mean clock 1063 of 1410 MHz, mean 84.0 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 74.0 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 79.7 | 1.08 | decode_tokens / busy_s |
| no time with every agent in a tool | 74.7 | 1.01 | wall - idle_all_in_tool |
| no re-prefill | 83.0 | 1.12 | wall - re-prefill |
| no re-prefill and no GPU idle | 90.2 | 1.22 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 139.5 | 1.88 | wall - prefill |
| decode only at the measured rows per step | 161.2 | 2.18 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.09 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 78.2 | 1.06 | step/rows + 3.61 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 72.6 | 0.98 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.33 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 96.1 | 1.30 | step/rows + 3.61 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 89.3 | 1.21 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.57 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 107.6 | 1.45 | step/rows + 3.61 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 99.9 | 1.35 | the line above x busy_s / wall |
