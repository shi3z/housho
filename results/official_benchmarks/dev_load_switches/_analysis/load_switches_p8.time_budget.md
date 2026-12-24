## load_switches_p8

wall 2200.7 s, GPU busy 1709.9 s (idle 22.3 %), 142127 generated + 412532 prefill tokens, 64.6 tok/s wall, 83.1 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 1040.0 | 47.26 | ESTIMATED | busy_s - c*prefill_tokens, c=1.624 ms/token (E1) +-104 s |
| new prefill | 307.6 | 13.98 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.459) |
| re-prefill after compaction | 362.3 | 16.46 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.541) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 175.0 | 7.95 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 4.1 | 0.18 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 310.2 | 14.09 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 299.1 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | 1.6 | 0.07 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 2200.8 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 1040.0, 'E2 pure-decode curve': 1126.3, 'E2 scaled by clock': 1248.4}; error +-104.2 s; rows rule (not used) 437.2 s; c = 1.624 ms per prompt token; telemetry check: 0.168 of samples work without emitting tokens (estimated prefill 30.4 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1101.9 s, model calls 10710.5 s, rebuilds 362.3 s, session queue 5.7 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 6.00 time-weighted (DERIVED), 5.99 per decode step (DERIVED); 72.2 ms per step; decode alone 44.0 ms per decode step and 136.7 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 6.3 | 7.9 |
| 2-4 | 1.9 | 2.1 |
| 5-8 | 91.8 | 89.9 |
| mean | 6.49 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1584.4 | 0.6 % | 98.1 % | 1.0 % | 55.5 % | 6.4 % | 36.3 % |
| s2 | dna-assembly | 1590.5 | 1.3 % | 97.6 % | 0.8 % | 55.3 % | 2.6 % | 39.7 % |
| s3 | fix-ocaml-gc | 1886.5 | 19.4 % | 79.5 % | 0.9 % | 46.6 % | 7.5 % | 25.4 % |
| s4 | install-windows-3.11 | 1644.0 | 5.7 % | 92.4 % | 1.4 % | 53.5 % | 5.8 % | 33.2 % |
| s5 | large-scale-text-editing | 1199.2 | 26.2 % | 72.4 % | 1.1 % | 42.0 % | 0.7 % | 29.7 % |
| s6 | mailman | 1608.1 | 1.4 % | 97.4 % | 0.8 % | 54.7 % | 6.4 % | 36.4 % |
| s7 | qemu-startup | 899.2 | 0.6 % | 98.1 % | 0.9 % | 55.5 % | 3.4 % | 39.2 % |
| s8 | rstan-to-pystan | 1799.2 | 14.9 % | 84.1 % | 0.8 % | 47.2 % | 8.3 % | 28.6 % |

Thermal (MEASURED, telemetry): throttled 83.4 % of the working samples (thermal 83.3 %), mean clock 1272 of 1410 MHz, mean 81.5 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 64.6 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 83.1 | 1.29 | decode_tokens / busy_s |
| no time with every agent in a tool | 70.2 | 1.09 | wall - idle_all_in_tool |
| no re-prefill | 77.3 | 1.20 | wall - re-prefill |
| no re-prefill and no GPU idle | 105.5 | 1.63 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 92.8 | 1.44 | wall - prefill |
| decode only at the measured rows per step | 136.7 | 2.12 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.40 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 89.6 | 1.39 | step/rows + 2.90 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 69.6 | 1.08 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.81 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 113.9 | 1.76 | step/rows + 2.90 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 88.5 | 1.37 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 5.24 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 130.4 | 2.02 | step/rows + 2.90 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 101.3 | 1.57 | the line above x busy_s / wall |
