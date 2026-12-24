## load_default_p8

wall 2679.7 s, GPU busy 2109.2 s (idle 21.3 %), 137572 generated + 389919 prefill tokens, 51.3 tok/s wall, 65.2 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 1489.6 | 55.59 | ESTIMATED | busy_s - c*prefill_tokens, c=1.589 ms/token (E1) +-79 s |
| new prefill | 310.4 | 11.58 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.501) |
| re-prefill after compaction | 309.2 | 11.54 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.499) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 252.8 | 9.44 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 3.5 | 0.13 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 311.9 | 11.64 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 300.8 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | 2.2 | 0.08 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 2679.6 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 1489.6, 'E2 pure-decode curve': 1332.2, 'E2 scaled by clock': 1456.2}; error +-78.7 s; rows rule (not used) 548.8 s; c = 1.589 ms per prompt token; telemetry check: 0.134 of samples work without emitting tokens (estimated prefill 23.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1860.8 s, model calls 10911.4 s, rebuilds 309.2 s, session queue 3.1 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 4.97 time-weighted (DERIVED), 4.65 per decode step (DERIVED); 71.5 ms per step; decode alone 50.5 ms per decode step and 92.4 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 11.7 | 14.0 |
| 2-4 | 19.4 | 21.2 |
| 5-8 | 68.8 | 64.8 |
| mean | 5.33 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | dna-assembly | 1647.0 | 1.1 % | 98.1 % | 0.6 % | 61.4 % | 3.7 % | 33.0 % |
| s2 | custom-memory-heap-crash | 1643.0 | 0.7 % | 98.5 % | 0.6 % | 61.5 % | 5.8 % | 31.2 % |
| s3 | fix-ocaml-gc | 2364.3 | 37.2 % | 62.2 % | 0.6 % | 42.8 % | 6.4 % | 13.1 % |
| s4 | install-windows-3.11 | 1883.6 | 13.6 % | 85.1 % | 0.9 % | 53.7 % | 3.5 % | 28.0 % |
| s5 | large-scale-text-editing | 1199.7 | 15.7 % | 83.3 % | 0.7 % | 50.7 % | 0.7 % | 31.9 % |
| s6 | mailman | 1673.9 | 2.7 % | 96.1 % | 0.9 % | 60.4 % | 6.2 % | 29.5 % |
| s7 | qemu-startup | 900.0 | 0.2 % | 98.7 % | 0.7 % | 53.9 % | 3.5 % | 41.3 % |
| s8 | rstan-to-pystan | 1799.6 | 25.6 % | 73.5 % | 0.6 % | 44.8 % | 5.8 % | 23.0 % |

Thermal (MEASURED, telemetry): throttled 90.3 % of the working samples (thermal 90.2 %), mean clock 1290 of 1410 MHz, mean 82.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 51.3 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 65.2 | 1.27 | decode_tokens / busy_s |
| no time with every agent in a tool | 56.7 | 1.10 | wall - idle_all_in_tool |
| no re-prefill | 58.0 | 1.13 | wall - re-prefill |
| no re-prefill and no GPU idle | 76.4 | 1.49 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 66.8 | 1.30 | wall - prefill |
| decode only at the measured rows per step | 92.4 | 1.80 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 3.02 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 91.3 | 1.78 | step/rows + 2.83 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 71.9 | 1.40 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 4.79 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 116.7 | 2.27 | step/rows + 2.83 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 91.9 | 1.79 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 6.60 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 134.1 | 2.61 | step/rows + 2.83 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 105.6 | 2.06 | the line above x busy_s / wall |
