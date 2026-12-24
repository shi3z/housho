## load_switches_p1

wall 1689.9 s, GPU busy 1216.3 s (idle 28.0 %), 32603 generated + 91478 prefill tokens, 19.3 tok/s wall, 26.8 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 1106.2 | 65.46 | ESTIMATED | busy_s - c*prefill_tokens, c=1.204 ms/token (E1) +-55 s |
| new prefill | 69.2 | 4.10 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.629) |
| re-prefill after compaction | 40.9 | 2.42 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.371) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 400.1 | 23.68 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 3.3 | 0.20 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 28.4 | 1.68 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 17.5 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 42.2 | 2.50 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | -0.4 | -0.02 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 1689.9 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 1106.2, 'E2 pure-decode curve': 1216.3, 'E2 scaled by clock': 1216.3}; error +-55.1 s; rows rule (not used) 318.8 s; c = 1.204 ms per prompt token; telemetry check: 0.061 of samples work without emitting tokens (estimated prefill 6.5 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 400.1 s, model calls 1175.9 s, rebuilds 40.9 s, session queue 0.0 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 0.90 time-weighted (DERIVED), 1.00 per decode step (DERIVED); 37.2 ms per step; decode alone 34.0 ms per decode step and 29.5 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 100.0 | 100.0 |
| mean | 1.00 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | large-scale-text-editing | 823.9 | 47.8 % | 52.2 % | 0.0 % | 52.1 % | 1.2 % | -1.1 % |
| s2 | mailman | 792.6 | 0.8 % | 99.2 % | 0.1 % | 85.9 % | 12.6 % | 0.6 % |

Thermal (MEASURED, telemetry): throttled 26.3 % of the working samples (thermal 26.1 %), mean clock 1392 of 1410 MHz, mean 69.2 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 19.3 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 26.8 | 1.39 | decode_tokens / busy_s |
| no time with every agent in a tool | 25.3 | 1.31 | wall - idle_all_in_tool |
| no re-prefill | 19.8 | 1.02 | wall - re-prefill |
| no re-prefill and no GPU idle | 27.7 | 1.44 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 20.6 | 1.07 | wall - prefill |
| decode only at the measured rows per step | 29.5 | 1.53 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 8.04 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 101.7 | 5.27 | step/rows + 2.81 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 73.2 | 3.80 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 12.76 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 134.4 | 6.97 | step/rows + 2.81 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 96.7 | 5.01 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 17.55 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 157.9 | 8.19 | step/rows + 2.81 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 113.7 | 5.89 | the line above x busy_s / wall |

note: runnable time from the timeline (1215.9 s) is below busy_s (1216.3 s): clocks or trace incomplete
