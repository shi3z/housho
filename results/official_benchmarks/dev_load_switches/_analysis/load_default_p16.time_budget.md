## load_default_p16

wall 2956.6 s, GPU busy 2633.0 s (idle 10.9 %), 208913 generated + 683652 prefill tokens, 70.7 tok/s wall, 79.3 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 1220.5 | 41.28 | ESTIMATED | busy_s - c*prefill_tokens, c=2.066 ms/token (E1) +-174 s |
| new prefill | 704.0 | 23.81 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.498) |
| re-prefill after compaction | 708.5 | 23.96 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.502) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 10.0 | 0.34 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 3.7 | 0.12 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 307.0 | 10.39 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 296.0 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | 2.8 | 0.09 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 2956.5 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 1220.5, 'E2 pure-decode curve': 1392.2, 'E2 scaled by clock': 1569.2}; error +-174.3 s; rows rule (not used) 614.7 s; c = 2.066 ms per prompt token; telemetry check: 0.214 of samples work without emitting tokens (estimated prefill 47.8 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1827.5 s, model calls 25688.1 s, rebuilds 708.5 s, session queue 3.5 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 9.33 time-weighted (DERIVED), 7.53 per decode step (DERIVED); 95.1 ms per step; decode alone 44.2 ms per decode step and 171.2 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 11.2 | 15.3 |
| 2-4 | 20.5 | 25.3 |
| 5-8 | 0.1 | 0.1 |
| 9-16 | 68.2 | 59.3 |
| mean | 10.04 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1800.0 | 0.7 % | 98.4 % | 0.6 % | 32.2 % | 3.6 % | 62.7 % |
| s10 | dna-assembly | 1799.8 | 1.1 % | 98.0 % | 0.8 % | 31.9 % | 4.2 % | 61.9 % |
| s11 | large-scale-text-editing | 1199.9 | 15.2 % | 83.9 % | 0.6 % | 26.3 % | 0.3 % | 57.3 % |
| s12 | install-windows-3.11 | 2285.2 | 1.3 % | 97.6 % | 0.9 % | 38.7 % | 4.5 % | 54.4 % |
| s13 | fix-ocaml-gc | 2581.7 | 23.6 % | 73.9 % | 2.1 % | 34.2 % | 8.4 % | 31.3 % |
| s14 | mailman | 1799.9 | 4.3 % | 94.0 % | 1.3 % | 30.6 % | 5.0 % | 58.4 % |
| s15 | rstan-to-pystan | 1799.9 | 0.9 % | 97.6 % | 1.0 % | 31.7 % | 7.8 % | 58.1 % |
| s16 | qemu-startup | 900.0 | 5.8 % | 92.7 % | 1.0 % | 28.1 % | 0.9 % | 63.7 % |
| s2 | dna-assembly | 1799.6 | 1.0 % | 98.2 % | 0.7 % | 32.0 % | 3.1 % | 63.1 % |
| s3 | fix-ocaml-gc | 2645.9 | 19.9 % | 78.7 % | 1.3 % | 33.4 % | 8.8 % | 36.5 % |
| s4 | install-windows-3.11 | 2332.4 | 4.2 % | 94.4 % | 1.1 % | 37.9 % | 4.1 % | 52.5 % |
| s5 | large-scale-text-editing | 1058.1 | 11.3 % | 87.2 % | 1.1 % | 27.4 % | 0.4 % | 59.4 % |
| s6 | mailman | 1799.7 | 0.5 % | 97.8 % | 1.3 % | 32.0 % | 8.6 % | 57.2 % |
| s7 | qemu-startup | 899.9 | 0.5 % | 98.1 % | 1.0 % | 29.1 % | 2.1 % | 66.9 % |
| s8 | custom-memory-heap-crash | 1799.8 | 0.6 % | 98.0 % | 1.0 % | 32.1 % | 4.3 % | 61.7 % |
| s9 | rstan-to-pystan | 1799.8 | 2.2 % | 96.7 % | 0.8 % | 31.6 % | 4.0 % | 61.1 % |

Thermal (MEASURED, telemetry): throttled 92.8 % of the working samples (thermal 92.7 %), mean clock 1251 of 1410 MHz, mean 83.2 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 70.7 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 79.3 | 1.12 | decode_tokens / busy_s |
| no time with every agent in a tool | 70.9 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 92.9 | 1.32 | wall - re-prefill |
| no re-prefill and no GPU idle | 108.6 | 1.54 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 135.3 | 1.91 | wall - prefill |
| decode only at the measured rows per step | 171.2 | 2.42 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.19 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 75.7 | 1.07 | step/rows + 3.27 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 67.4 | 0.95 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.48 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 92.4 | 1.31 | step/rows + 3.27 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 82.3 | 1.16 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.79 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 102.9 | 1.46 | step/rows + 3.27 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 91.7 | 1.30 | the line above x busy_s / wall |
