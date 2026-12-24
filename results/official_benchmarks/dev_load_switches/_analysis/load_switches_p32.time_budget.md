## load_switches_p32

wall 3260.3 s, GPU busy 2934.7 s (idle 10.0 %), 288280 generated + 877522 prefill tokens, 88.4 tok/s wall, 98.2 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 832.3 | 25.53 | ESTIMATED | busy_s - c*prefill_tokens, c=2.396 ms/token (E1) +-449 s |
| new prefill | 1149.1 | 35.24 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.547) |
| re-prefill after compaction | 953.3 | 29.24 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.453) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 0.4 | 0.01 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 4.6 | 0.14 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 317.9 | 9.75 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 306.8 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | 2.7 | 0.08 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 3260.3 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 832.3, 'E2 pure-decode curve': 1504.1, 'E2 scaled by clock': 1730.1}; error +-448.9 s; rows rule (not used) 723.9 s; c = 2.396 ms per prompt token; telemetry check: 0.252 of samples work without emitting tokens (estimated prefill 64.5 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 2825.2 s, model calls 46898.1 s, rebuilds 953.3 s, session queue 16.7 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 15.28 time-weighted (DERIVED), 10.72 per decode step (DERIVED); 109.4 ms per step; decode alone 31.0 ms per decode step and 346.3 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 1.5 | 2.3 |
| 2-4 | 12.6 | 18.3 |
| 5-8 | 24.7 | 31.8 |
| 9-16 | 0.0 | 0.0 |
| 17-32 | 61.2 | 47.6 |
| mean | 16.34 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1800.0 | 0.3 % | 98.8 % | 0.7 % | 15.5 % | 3.1 % | 80.2 % |
| s10 | dna-assembly | 1799.2 | 1.0 % | 97.9 % | 0.8 % | 15.3 % | 3.1 % | 79.4 % |
| s11 | fix-ocaml-gc | 2896.3 | 11.1 % | 86.9 % | 1.7 % | 21.4 % | 8.5 % | 57.0 % |
| s12 | install-windows-3.11 | 2660.6 | 3.2 % | 95.3 % | 1.1 % | 23.3 % | 3.3 % | 68.7 % |
| s13 | large-scale-text-editing | 1199.4 | 19.1 % | 78.8 % | 1.5 % | 12.3 % | 0.3 % | 66.2 % |
| s14 | mailman | 1799.4 | 0.3 % | 98.3 % | 1.1 % | 15.4 % | 4.8 % | 78.1 % |
| s15 | rstan-to-pystan | 1799.4 | 2.9 % | 95.6 % | 1.2 % | 15.1 % | 4.7 % | 75.8 % |
| s16 | qemu-startup | 900.2 | 0.1 % | 98.9 % | 0.7 % | 14.1 % | 1.1 % | 83.7 % |
| s17 | custom-memory-heap-crash | 1799.5 | 0.3 % | 98.5 % | 0.8 % | 15.5 % | 2.8 % | 80.2 % |
| s18 | dna-assembly | 1799.5 | 0.8 % | 98.1 % | 0.8 % | 15.3 % | 4.6 % | 78.2 % |
| s19 | fix-ocaml-gc | 2605.3 | 1.3 % | 97.0 % | 1.6 % | 23.8 % | 9.3 % | 63.9 % |
| s2 | dna-assembly | 1799.1 | 7.3 % | 91.8 % | 0.6 % | 14.3 % | 2.1 % | 75.4 % |
| s20 | install-windows-3.11 | 2683.0 | 3.7 % | 95.1 % | 0.8 % | 23.1 % | 2.7 % | 69.3 % |
| s21 | large-scale-text-editing | 1200.1 | 11.5 % | 86.7 % | 1.4 % | 13.0 % | 0.4 % | 73.4 % |
| s22 | mailman | 1799.6 | 0.3 % | 98.7 % | 0.8 % | 15.5 % | 4.5 % | 78.7 % |
| s23 | rstan-to-pystan | 1799.7 | 4.0 % | 94.6 % | 1.1 % | 14.9 % | 2.8 % | 77.0 % |
| s24 | qemu-startup | 900.2 | 0.1 % | 98.7 % | 0.8 % | 14.1 % | 1.6 % | 83.0 % |
| s25 | dna-assembly | 1799.8 | 0.8 % | 97.9 % | 1.1 % | 15.3 % | 3.9 % | 78.6 % |
| s26 | custom-memory-heap-crash | 1799.8 | 0.3 % | 98.6 % | 0.7 % | 15.5 % | 2.9 % | 80.3 % |
| s27 | fix-ocaml-gc | 2890.5 | 10.8 % | 86.7 % | 2.3 % | 21.5 % | 7.7 % | 57.5 % |
| s3 | fix-ocaml-gc | 2937.8 | 14.1 % | 84.4 % | 1.2 % | 21.1 % | 7.4 % | 55.9 % |
| s4 | large-scale-text-editing | 1199.1 | 10.8 % | 87.1 % | 1.5 % | 13.0 % | 0.3 % | 73.8 % |
| s5 | mailman | 1799.2 | 0.2 % | 98.4 % | 1.1 % | 15.5 % | 3.6 % | 79.4 % |
| s6 | install-windows-3.11 | 2665.6 | 3.5 % | 95.4 % | 0.8 % | 23.3 % | 4.3 % | 67.8 % |
| s7 | qemu-startup | 900.0 | 0.1 % | 98.8 % | 0.8 % | 14.1 % | 0.9 % | 83.8 % |
| s8 | rstan-to-pystan | 1799.2 | 35.2 % | 63.7 % | 0.9 % | 10.6 % | 2.0 % | 51.1 % |
| s9 | custom-memory-heap-crash | 1799.2 | 0.3 % | 98.4 % | 0.8 % | 15.5 % | 2.8 % | 80.1 % |

Thermal (MEASURED, telemetry): throttled 95.8 % of the working samples (thermal 95.6 %), mean clock 1226 of 1410 MHz, mean 83.4 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 88.4 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 98.2 | 1.11 | decode_tokens / busy_s |
| no time with every agent in a tool | 88.4 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 125.0 | 1.41 | wall - re-prefill |
| no re-prefill and no GPU idle | 145.5 | 1.65 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 249.0 | 2.82 | wall - prefill |
| decode only at the measured rows per step | 346.3 | 3.92 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 1.75 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 72.8 | 0.82 | step/rows + 3.04 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 65.5 | 0.74 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 2.78 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 88.1 | 1.00 | step/rows + 3.04 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 79.3 | 0.90 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 3.83 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 97.6 | 1.10 | step/rows + 3.04 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 87.9 | 0.99 | the line above x busy_s / wall |
