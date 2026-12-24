# Tool wait of load_switches_p16

16 sessions, 817 relayed calls, tool wait 2216.7 s = 8.0 % of the summed agent wall (27726.7 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.065 s (min 0.05, p50 0.072, p90 0.087, p99 1.501, max 1.698; n = 131, 3 above 1 s). Over all calls: 52.97 s = 2.4 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 453 | 272 | 39.3 | 1.8 % | 0.073 | 0.09 | 0.6 | 1.7 |
| search | 115 | 0 | 12.1 | 0.5 % | 0.078 | 0.12 | 0.6 | 0.7 |
| build | 21 | 0 | 260.9 | 11.8 % | 0.394 | 4.65 | 244.6 | 244.6 |
| test | 80 | 0 | 522.1 | 23.6 % | 0.494 | 23.14 | 49.5 | 49.5 |
| script | 55 | 0 | 192.8 | 8.7 % | 0.105 | 2.48 | 148.0 | 148.0 |
| network | 35 | 0 | 182.0 | 8.2 % | 1.541 | 7.28 | 57.1 | 57.1 |
| vm | 12 | 0 | 45.1 | 2.0 % | 0.092 | 7.62 | 36.5 | 36.5 |
| sleep | 17 | 0 | 952.4 | 43.0 % | 7.084 | 240.08 | 240.1 | 240.1 |
| other | 29 | 2 | 10.0 | 0.5 % | 0.106 | 1.08 | 1.3 | 1.3 |
| all | 817 | | 2216.7 | 100 % | 0.078 | 0.84 | 49.5 | 244.6 |
| start-up overhead inside the above (ESTIMATED) | 817 | | 53.0 | 2.4 % | | | | |

Ambiguous (two or more heavy categories in one call): 41 calls, 127.1 s = 5.7 % of tool wait. `sleep N` requested by the model inside any call: 941.1 s.
Ended by the harness's command timeout: 0 calls, 0 s; cut by the end of the session: 1 calls, 147.98 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 17 (74.6 % of tool wait); above 120 s: 5 (46.1 %); top 1 % of calls (8): 57.4 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| custom-memory-heap-crash | 132 | 26.0 | 1.2 % |
| dna-assembly | 64 | 93.0 | 4.2 % |
| fix-ocaml-gc | 196 | 877.3 | 39.6 % |
| install-windows-3.11 | 150 | 168.8 | 7.6 % |
| large-scale-text-editing | 29 | 390.7 | 17.6 % |
| mailman | 125 | 15.4 | 0.7 % |
| qemu-startup | 40 | 58.7 | 2.6 % |
| rstan-to-pystan | 81 | 586.6 | 26.5 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.6 % | 99.2 % | 8.6 % | 90.6 % | 0.1 % | 0.6 % |
| s2 | fix-ocaml-gc | budget | 3600 | 2508 | 24.1 % | 75.7 % | 15.9 % | 59.9 % | 0.2 % | 16.8 % |
| s3 | dna-assembly | TIME LIMIT | 1800 | 1799 | 0.9 % | 98.8 % | 5.8 % | 93.0 % | 0.3 % | 0.9 % |
| s4 | install-windows-3.11 | budget | 3600 | 2153 | 3.0 % | 96.7 % | 10.6 % | 86.1 % | 0.3 % | 1.8 % |
| s5 | large-scale-text-editing | TIME LIMIT | 1200 | 1201 | 16.9 % | 82.7 % | 3.1 % | 79.6 % | 0.4 % | 16.9 % |
| s6 | mailman | TIME LIMIT | 1800 | 1799 | 0.4 % | 99.3 % | 10.0 % | 89.3 % | 0.3 % | 0.4 % |
| s7 | qemu-startup | TIME LIMIT | 900 | 899 | 6.1 % | 93.3 % | 3.8 % | 89.5 % | 0.6 % | 6.1 % |
| s8 | rstan-to-pystan | TIME LIMIT | 1800 | 1799 | 13.9 % | 85.8 % | 6.0 % | 79.8 % | 0.4 % | 13.9 % |
| s9 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1799 | 0.8 % | 98.8 % | 8.5 % | 90.3 % | 0.4 % | 0.8 % |
| s10 | dna-assembly | TIME LIMIT | 1800 | 1799 | 4.2 % | 95.5 % | 6.6 % | 88.9 % | 0.3 % | 4.2 % |
| s11 | fix-ocaml-gc | budget | 3600 | 2309 | 11.8 % | 88.1 % | 15.7 % | 72.4 % | 0.1 % | 7.6 % |
| s12 | install-windows-3.11 | budget | 3600 | 2204 | 4.7 % | 95.2 % | 9.6 % | 85.6 % | 0.1 % | 2.9 % |
| s13 | large-scale-text-editing | TIME LIMIT | 1200 | 1201 | 15.7 % | 83.9 % | 3.3 % | 80.6 % | 0.4 % | 15.7 % |
| s14 | mailman | TIME LIMIT | 1800 | 1799 | 0.5 % | 99.3 % | 8.7 % | 90.6 % | 0.3 % | 0.4 % |
| s15 | rstan-to-pystan | done | 1800 | 1757 | 19.2 % | 80.6 % | 5.4 % | 75.2 % | 0.2 % | 18.7 % |
| s16 | qemu-startup | TIME LIMIT | 900 | 899 | 0.4 % | 99.3 % | 4.7 % | 94.6 % | 0.3 % | 0.4 % |

Median agent: tools 4.7 % (max 24.1 %), model 95.5 %, own GPU part 8.5 %, waiting for the shared GPU 88.9 %; wall 1799.334 s.
Timed out: 11 agents; tools took 833.7 s of their 16800.0 s of limits (per agent p50 0.9 %, max 16.9 %; above 10 %: 3).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 3.73 | 0.17 | 51 turns; 132 of 495 turns have 2+ model-issued execs; 1.253 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 52.97 | 2.39 | 0.065 s x 817 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 46.2 | 2.08 | 2 of 17 calls >= 30 s are followed by a read-only turn; 0 long calls (0.0 s) ended in a timeout; run_background used 2 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (42.96 is spent) | 17 calls, 952.4 s; 7 start a background job in the same call; in 5 (498.5 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 10.63 | 0.48 | 131 stat calls (14.56 s), 21 second reads (1.46 s) |
