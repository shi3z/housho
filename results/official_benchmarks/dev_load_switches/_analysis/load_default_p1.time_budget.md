## load_default_p1

wall 2181.9 s, GPU busy 1049.4 s (idle 51.9 %), 23464 generated + 58116 prefill tokens, 10.8 tok/s wall, 22.4 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 981.4 | 44.98 | ESTIMATED | busy_s - c*prefill_tokens, c=1.171 ms/token (E1) +-39 s |
| new prefill | 32.0 | 1.47 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.470) |
| re-prefill after compaction | 36.1 | 1.65 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.530) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 891.1 | 40.84 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 3.9 | 0.18 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 190.2 | 8.72 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 179.2 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 48.1 | 2.20 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | -0.8 | -0.04 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 2182.0 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 981.4, 'E2 pure-decode curve': 903.4, 'E2 scaled by clock': 904.7}; error +-39.0 s; rows rule (not used) 301.0 s; c = 1.171 ms per prompt token; telemetry check: 0.027 of samples work without emitting tokens (estimated prefill 3.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1017.4 s, model calls 1014.2 s, rebuilds 36.1 s, session queue 0.0 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 0.93 time-weighted (DERIVED), 1.00 per decode step (DERIVED); 44.6 ms per step; decode alone 42.0 ms per decode step and 23.9 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 100.0 | 100.0 |
| mean | 1.00 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | large-scale-text-editing | 267.0 | 35.0 % | 65.0 % | 0.0 % | 64.2 % | 1.6 % | -0.9 % |
| s2 | mailman | 1799.9 | 51.3 % | 48.7 % | 0.0 % | 45.2 % | 3.5 % | -0.1 % |

Thermal (MEASURED, telemetry): throttled 7.9 % of the working samples (thermal 7.9 %), mean clock 1408 of 1410 MHz, mean 70.1 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 10.8 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 22.4 | 2.08 | decode_tokens / busy_s |
| no time with every agent in a tool | 18.2 | 1.69 | wall - idle_all_in_tool |
| no re-prefill | 10.9 | 1.02 | wall - re-prefill |
| no re-prefill and no GPU idle | 23.2 | 2.15 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 11.1 | 1.03 | wall - prefill |
| decode only at the measured rows per step | 23.9 | 2.22 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 14.42 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 106.9 | 9.94 | step/rows + 2.48 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 51.4 | 4.78 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 22.89 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 143.6 | 13.35 | step/rows + 2.48 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 69.1 | 6.42 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 31.49 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 170.8 | 15.88 | step/rows + 2.48 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 82.2 | 7.64 | the line above x busy_s / wall |

note: runnable time from the timeline (1048.6 s) is below busy_s (1049.4 s): clocks or trace incomplete
