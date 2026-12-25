## load_default_p32

wall 3394.4 s, GPU busy 3035.0 s (idle 10.6 %), 275981 generated + 978170 prefill tokens, 81.3 tok/s wall, 90.9 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode | 743.0 | 21.89 | ESTIMATED | busy_s - c*prefill_tokens, c=2.343 ms/token (E1) +-410 s |
| new prefill | 1285.6 | 37.87 | ESTIMATED | c*prefill_tokens x (1 - ledger share of recomputed tokens) (share 0.561) |
| re-prefill after compaction | 1006.4 | 29.65 | ESTIMATED | c*prefill_tokens x ledger share of compaction_rebuild+thinking_strip+fork (0.439) |
| state and KV transfers (host<->GPU) | 0.0 | 0.00 | DERIVED | bytes_to_gpu = bytes_to_host = evictions = restores = 0 -> no host<->GPU transfer took place |
| GPU idle: every live agent waits for a tool | 8.6 | 0.25 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] |
| GPU idle: before the first step | 4.5 | 0.13 | DERIVED | first_step_unix_ms - time of stats_before.json |
| GPU idle: after the last step (verifier, teardown) | 343.5 | 10.12 | DERIVED | time of stats_after.json - last_step_unix_ms (of it 332.5 s until the last verifier finished) |
| GPU idle: no session alive between steps (between trials) | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended |
| other runtime + scheduler idle with runnable work (not separable) | 2.8 | 0.08 | DERIVED | time with >=1 agent alive and not in a tool, minus busy_s: sampling, logit readback, callbacks, tokenising, HTTP, snapshot copies, any wait for a step |
| **sum** | 3394.4 | 100.00 | | |

Attribution (E1): decode time by estimate {'E1 rebuild-calibrated': 743.0, 'E2 pure-decode curve': 1350.9, 'E2 scaled by clock': 1562.6}; error +-409.8 s; rows rule (not used) 666.1 s; c = 2.343 ms per prompt token; telemetry check: 0.267 of samples work without emitting tokens (estimated prefill 67.5 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1111.2 s, model calls 49770.3 s, rebuilds 1006.4 s, session queue 15.3 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 15.63 time-weighted (DERIVED), 11.82 per decode step (DERIVED); 130.4 ms per step; decode alone 31.9 ms per decode step and 371.4 tok/s (ESTIMATED). Histogram: not logged.

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 3.8 | 6.2 |
| 2-4 | 0.9 | 1.4 |
| 5-8 | 36.0 | 46.0 |
| 9-16 | 0.0 | 0.0 |
| 17-32 | 59.2 | 46.4 |
| mean | 16.76 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1800.1 | 0.2 % | 99.2 % | 0.6 % | 14.2 % | 4.0 % | 80.9 % |
| s10 | dna-assembly | 1799.2 | 0.7 % | 97.8 % | 1.0 % | 14.1 % | 3.8 % | 79.9 % |
| s11 | fix-ocaml-gc | 2905.3 | 0.5 % | 98.0 % | 1.2 % | 22.0 % | 8.3 % | 67.8 % |
| s12 | install-windows-3.11 | 2992.2 | 6.8 % | 91.9 % | 1.0 % | 21.4 % | 3.4 % | 67.2 % |
| s13 | large-scale-text-editing | 1199.4 | 3.8 % | 95.2 % | 0.7 % | 13.3 % | 0.3 % | 81.6 % |
| s14 | mailman | 1799.7 | 0.2 % | 98.7 % | 0.8 % | 14.2 % | 3.7 % | 80.7 % |
| s15 | qemu-startup | 899.4 | 13.4 % | 85.4 % | 0.8 % | 12.0 % | 1.6 % | 71.8 % |
| s16 | rstan-to-pystan | 1799.8 | 0.8 % | 98.0 % | 0.9 % | 14.1 % | 2.0 % | 81.8 % |
| s17 | custom-memory-heap-crash | 1799.8 | 0.4 % | 98.5 % | 0.9 % | 14.2 % | 4.0 % | 80.4 % |
| s18 | dna-assembly | 1799.8 | 0.7 % | 98.0 % | 1.1 % | 14.2 % | 1.5 % | 82.3 % |
| s19 | fix-ocaml-gc | 3046.4 | 5.6 % | 93.4 % | 0.9 % | 21.0 % | 8.5 % | 63.9 % |
| s2 | dna-assembly | 1800.1 | 0.7 % | 98.3 % | 0.7 % | 14.1 % | 6.8 % | 77.5 % |
| s20 | large-scale-text-editing | 1202.3 | 5.7 % | 92.3 % | 1.4 % | 12.9 % | 0.3 % | 79.1 % |
| s21 | install-windows-3.11 | 2908.6 | 1.2 % | 97.6 % | 0.9 % | 22.0 % | 2.9 % | 72.7 % |
| s22 | mailman | 1799.8 | 0.2 % | 98.7 % | 0.9 % | 14.2 % | 4.1 % | 80.4 % |
| s23 | qemu-startup | 899.8 | 0.1 % | 98.8 % | 1.0 % | 13.9 % | 2.7 % | 82.2 % |
| s24 | custom-memory-heap-crash | 1799.8 | 0.4 % | 98.6 % | 0.8 % | 14.1 % | 5.2 % | 79.3 % |
| s25 | rstan-to-pystan | 1799.8 | 0.9 % | 98.2 % | 0.7 % | 14.1 % | 2.8 % | 81.3 % |
| s26 | fix-ocaml-gc | 2867.3 | 1.3 % | 97.1 % | 1.3 % | 21.2 % | 7.6 % | 68.4 % |
| s27 | dna-assembly | 1799.8 | 0.6 % | 98.2 % | 0.9 % | 14.2 % | 1.9 % | 82.1 % |
| s3 | install-windows-3.11 | 2909.6 | 1.9 % | 96.7 % | 1.0 % | 22.0 % | 4.5 % | 70.2 % |
| s4 | fix-ocaml-gc | 2905.4 | 0.5 % | 97.3 % | 1.9 % | 22.0 % | 8.3 % | 67.1 % |
| s5 | mailman | 1799.1 | 0.3 % | 98.6 % | 0.9 % | 14.1 % | 4.9 % | 79.6 % |
| s6 | large-scale-text-editing | 1199.2 | 9.6 % | 89.0 % | 1.1 % | 12.6 % | 0.4 % | 76.0 % |
| s7 | qemu-startup | 899.2 | 11.2 % | 87.5 % | 1.0 % | 12.3 % | 1.7 % | 73.5 % |
| s8 | rstan-to-pystan | 1799.2 | 0.8 % | 98.2 % | 0.8 % | 14.1 % | 2.9 % | 81.1 % |
| s9 | custom-memory-heap-crash | 1799.2 | 0.4 % | 98.6 % | 0.9 % | 14.1 % | 5.4 % | 79.1 % |

Thermal (MEASURED, telemetry): throttled 93.6 % of the working samples (thermal 93.3 %), mean clock 1219 of 1410 MHz, mean 83.5 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 81.3 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 90.9 | 1.12 | decode_tokens / busy_s |
| no time with every agent in a tool | 81.5 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 115.6 | 1.42 | wall - re-prefill |
| no re-prefill and no GPU idle | 136.0 | 1.67 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 250.3 | 3.08 | wall - prefill |
| decode only at the measured rows per step | 371.4 | 4.57 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 1.91 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 67.8 | 0.83 | step/rows + 3.54 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 60.6 | 0.75 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.03 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 80.9 | 0.99 | step/rows + 3.54 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 72.3 | 0.89 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.16 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 88.8 | 1.09 | step/rows + 3.54 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 79.4 | 0.98 | the line above x busy_s / wall |
