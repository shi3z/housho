## load_switches_p16

wall 2844.8 s, GPU busy 2425.0 s (idle 14.8 %), 214271 generated + 578450 prefill tokens, 75.3 tok/s wall, 88.4 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 1313.4 | 46.17 | ESTIMATED | busy_s - c*prefill_tokens, c=1.922 ms/token (E1) +-135 s |
| new prefill | 615.2 | 21.62 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.553) |
| re-prefill after compaction | 496.5 | 17.45 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.447) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 80.2 | 2.82 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 4.1 | 0.14 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 332.7 | 11.70 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 321.7 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | 2.7 | 0.10 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 2844.8 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 1313.4, 'E2 pure-decode curve': 1418.1, 'E2 scaled by clock': 1583.0}; error +-134.8 s; rows rule (not used) 653.9 s; c = 1.922 ms per prompt token; telemetry check: 0.190 of samples work without emitting tokens (estimated prefill 39.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 2216.7 s, model calls 24941.5 s, rebuilds 496.5 s, session queue 10.2 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 9.87 time-weighted (DERIVED), 7.61 per decode step (DERIVED); 86.2 ms per step; decode alone 46.8 ms per decode step and 163.1 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 9.8 | 13.6 |
| 2-4 | 16.1 | 20.5 |
| 5-8 | 0.7 | 0.8 |
| 9-16 | 73.4 | 65.2 |
| mean | 10.51 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1800.0 | 0.6 % | 98.3 % | 0.9 % | 37.1 % | 5.2 % | 56.0 % |
| s10 | dna-assembly | 1799.4 | 4.2 % | 94.6 % | 0.9 % | 36.1 % | 2.7 % | 55.8 % |
| s11 | fix-ocaml-gc | 2309.0 | 11.8 % | 87.2 % | 0.9 % | 40.5 % | 7.4 % | 39.3 % |
| s12 | install-windows-3.11 | 2203.9 | 4.7 % | 94.6 % | 0.6 % | 42.5 % | 3.0 % | 49.2 % |
| s13 | large-scale-text-editing | 1201.7 | 15.7 % | 82.5 % | 1.4 % | 28.6 % | 0.4 % | 53.5 % |
| s14 | mailman | 1799.5 | 0.5 % | 98.5 % | 0.7 % | 37.2 % | 5.1 % | 56.2 % |
| s15 | rstan-to-pystan | 1756.8 | 19.2 % | 79.9 % | 0.7 % | 28.8 % | 2.6 % | 48.5 % |
| s16 | qemu-startup | 899.5 | 0.4 % | 98.4 % | 0.9 % | 31.5 % | 1.9 % | 65.0 % |
| s2 | fix-ocaml-gc | 2507.9 | 24.1 % | 74.2 % | 1.6 % | 37.3 % | 7.7 % | 29.2 % |
| s3 | dna-assembly | 1799.1 | 0.9 % | 97.9 % | 0.9 % | 37.2 % | 1.5 % | 59.2 % |
| s4 | install-windows-3.11 | 2153.5 | 3.0 % | 95.9 % | 0.8 % | 43.4 % | 3.9 % | 48.6 % |
| s5 | large-scale-text-editing | 1201.7 | 16.9 % | 81.3 % | 1.3 % | 27.3 % | 0.3 % | 53.7 % |
| s6 | mailman | 1799.2 | 0.4 % | 98.1 % | 1.2 % | 37.3 % | 6.5 % | 54.3 % |
| s7 | qemu-startup | 899.3 | 6.1 % | 92.3 % | 1.0 % | 30.0 % | 1.0 % | 61.4 % |
| s8 | rstan-to-pystan | 1799.3 | 13.9 % | 84.8 % | 1.0 % | 31.0 % | 2.7 % | 51.0 % |
| s9 | custom-memory-heap-crash | 1799.4 | 0.8 % | 97.8 % | 1.0 % | 37.0 % | 5.0 % | 55.8 % |

Thermal (MEASURED, telemetry): throttled 88.6 % of the working samples (thermal 88.5 %), mean clock 1263 of 1410 MHz, mean 83.0 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 75.3 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 88.4 | 1.17 | decode_tokens / busy_s |
| no time with every agent in a tool | 77.5 | 1.03 | wall - idle_all_in_tool |
| no re-prefill | 91.2 | 1.21 | wall - re-prefill |
| no re-prefill and no GPU idle | 111.1 | 1.48 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 123.6 | 1.64 | wall - prefill |
| decode only at the measured rows per step | 163.1 | 2.17 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.06 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 85.9 | 1.14 | step/rows + 2.70 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 73.2 | 0.97 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.27 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 108.1 | 1.44 | step/rows + 2.70 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 92.2 | 1.22 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.50 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 122.8 | 1.63 | step/rows + 2.70 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 104.7 | 1.39 | the line above x busy_s / wall |
