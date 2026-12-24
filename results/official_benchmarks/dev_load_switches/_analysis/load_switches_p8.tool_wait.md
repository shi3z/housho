# Tool wait of load_switches_p8

8 sessions, 597 relayed calls, tool wait 1101.9 s = 9.0 % of the summed agent wall (12210.9 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.065 s (min 0.053, p50 0.072, p90 0.08, p99 0.897, max 1.271; n = 139, 1 above 1 s). Over all calls: 38.64 s = 3.5 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 380 | 262 | 29.9 | 2.7 % | 0.072 | 0.08 | 0.2 | 1.3 |
| search | 80 | 0 | 9.8 | 0.9 % | 0.079 | 0.18 | 1.0 | 1.0 |
| build | 13 | 0 | 246.8 | 22.4 % | 0.415 | 4.54 | 238.3 | 238.3 |
| test | 51 | 0 | 355.8 | 32.3 % | 0.300 | 20.80 | 120.0 | 120.0 |
| script | 32 | 0 | 6.7 | 0.6 % | 0.118 | 0.45 | 0.7 | 0.7 |
| network | 10 | 0 | 32.0 | 2.9 % | 3.121 | 9.89 | 9.9 | 9.9 |
| vm | 4 | 0 | 8.7 | 0.8 % | 0.107 | 8.42 | 8.4 | 8.4 |
| sleep | 9 | 0 | 400.9 | 36.4 % | 8.385 | 126.95 | 126.9 | 126.9 |
| other | 18 | 1 | 11.3 | 1.0 % | 0.095 | 3.21 | 4.0 | 4.0 |
| all | 597 | | 1101.9 | 100 % | 0.075 | 0.41 | 40.3 | 238.3 |
| start-up overhead inside the above (ESTIMATED) | 597 | | 38.6 | 3.5 % | | | | |

Ambiguous (two or more heavy categories in one call): 28 calls, 51.8 s = 4.7 % of tool wait. `sleep N` requested by the model inside any call: 402.9 s.
Ended by the harness's command timeout: 1 calls, 120.01 s; cut by the end of the session: 2 calls, 162.66 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 9 (77.5 % of tool wait); above 120 s: 4 (54.9 %); top 1 % of calls (5): 64.0 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| custom-memory-heap-crash | 76 | 10.2 | 0.9 % |
| dna-assembly | 34 | 21.3 | 1.9 % |
| fix-ocaml-gc | 103 | 366.4 | 33.2 % |
| install-windows-3.11 | 125 | 93.3 | 8.5 % |
| large-scale-text-editing | 23 | 313.8 | 28.5 % |
| mailman | 80 | 23.0 | 2.1 % |
| qemu-startup | 23 | 5.2 | 0.5 % |
| rstan-to-pystan | 133 | 268.7 | 24.4 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | budget | 1800 | 1584 | 0.6 % | 99.1 % | 14.9 % | 84.2 % | 0.2 % | 0.6 % |
| s2 | dna-assembly | budget | 1800 | 1591 | 1.3 % | 98.3 % | 11.5 % | 86.8 % | 0.3 % | 1.2 % |
| s3 | fix-ocaml-gc | budget | 3600 | 1886 | 19.4 % | 80.4 % | 16.7 % | 63.7 % | 0.2 % | 10.2 % |
| s4 | install-windows-3.11 | budget | 3600 | 1644 | 5.7 % | 93.8 % | 15.6 % | 78.2 % | 0.5 % | 2.6 % |
| s5 | large-scale-text-editing | TIME LIMIT | 1200 | 1199 | 26.2 % | 73.4 % | 7.0 % | 66.4 % | 0.4 % | 26.1 % |
| s6 | mailman | budget | 1800 | 1608 | 1.4 % | 98.3 % | 15.2 % | 83.0 % | 0.3 % | 1.3 % |
| s7 | qemu-startup | TIME LIMIT | 900 | 899 | 0.6 % | 99.0 % | 11.6 % | 87.4 % | 0.4 % | 0.6 % |
| s8 | rstan-to-pystan | TIME LIMIT | 1800 | 1799 | 14.9 % | 84.9 % | 15.8 % | 69.1 % | 0.1 % | 14.9 % |

Median agent: tools 5.7 % (max 26.2 %), model 98.3 %, own GPU part 15.2 %, waiting for the shared GPU 83.0 %; wall 1608.023 s.
Timed out: 3 agents; tools took 587.7 s of their 3900.0 s of limits (per agent p50 14.9 %, max 26.1 %; above 10 %: 2).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 4.0 | 0.36 | 52 turns; 90 of 312 turns have 2+ model-issued execs; 1.212 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 38.64 | 3.51 | 0.065 s x 597 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 0.0 | 0.0 | 0 of 9 calls >= 30 s are followed by a read-only turn; 1 long calls (120.0 s) ended in a timeout; run_background used 1 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (36.39 is spent) | 9 calls, 400.9 s; 3 start a background job in the same call; in 1 (100.1 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 8.14 | 0.74 | 139 stat calls (11.98 s), 8 second reads (0.51 s) |
