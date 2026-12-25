# Tool wait of load_default_p8

8 sessions, 539 relayed calls, tool wait 1860.8 s = 14.2 % of the summed agent wall (13110.6 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.064 s (min 0.059, p50 0.072, p90 0.091, p99 1.601, max 1.601; n = 96, 2 above 1 s). Over all calls: 34.42 s = 1.8 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 299 | 205 | 25.9 | 1.4 % | 0.073 | 0.09 | 0.3 | 1.6 |
| search | 66 | 0 | 5.4 | 0.3 % | 0.077 | 0.10 | 0.2 | 0.2 |
| build | 12 | 0 | 9.2 | 0.5 % | 0.412 | 1.16 | 4.6 | 4.6 |
| test | 51 | 0 | 383.2 | 20.6 % | 1.487 | 20.07 | 120.0 | 120.0 |
| script | 59 | 0 | 14.8 | 0.8 % | 0.097 | 0.51 | 4.5 | 4.5 |
| network | 13 | 0 | 61.8 | 3.3 % | 2.708 | 11.73 | 14.9 | 14.9 |
| vm | 6 | 0 | 0.6 | 0.0 % | 0.092 | 0.12 | 0.1 | 0.1 |
| sleep | 15 | 0 | 1356.3 | 72.9 % | 100.069 | 181.00 | 240.1 | 240.1 |
| other | 18 | 4 | 3.5 | 0.2 % | 0.083 | 0.87 | 1.2 | 1.2 |
| all | 539 | | 1860.8 | 100 % | 0.079 | 1.39 | 120.0 | 240.1 |
| start-up overhead inside the above (ESTIMATED) | 539 | | 34.4 | 1.8 % | | | | |

Ambiguous (two or more heavy categories in one call): 20 calls, 171.3 s = 9.2 % of tool wait. `sleep N` requested by the model inside any call: 1353.5 s.
Ended by the harness's command timeout: 2 calls, 240.01 s; cut by the end of the session: 0 calls, 0 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 12 (77.7 % of tool wait); above 120 s: 6 (51.7 %); top 1 % of calls (5): 45.2 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| custom-memory-heap-crash | 81 | 11.6 | 0.6 % |
| dna-assembly | 34 | 18.9 | 1.0 % |
| fix-ocaml-gc | 102 | 878.8 | 47.2 % |
| install-windows-3.11 | 95 | 255.5 | 13.7 % |
| large-scale-text-editing | 22 | 188.4 | 10.1 % |
| mailman | 109 | 45.4 | 2.4 % |
| qemu-startup | 19 | 1.6 | 0.1 % |
| rstan-to-pystan | 77 | 460.7 | 24.8 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | dna-assembly | budget | 1800 | 1647 | 1.1 % | 98.7 % | 15.2 % | 83.5 % | 0.1 % | 1.0 % |
| s2 | custom-memory-heap-crash | budget | 1800 | 1643 | 0.7 % | 99.1 % | 17.2 % | 81.9 % | 0.2 % | 0.6 % |
| s3 | fix-ocaml-gc | budget | 3600 | 2364 | 37.2 % | 62.8 % | 22.5 % | 40.3 % | 0.0 % | 24.4 % |
| s4 | install-windows-3.11 | budget | 3600 | 1884 | 13.6 % | 86.0 % | 14.8 % | 71.2 % | 0.5 % | 7.1 % |
| s5 | large-scale-text-editing | TIME LIMIT | 1200 | 1200 | 15.7 % | 84.0 % | 9.2 % | 74.8 % | 0.3 % | 15.7 % |
| s6 | mailman | budget | 1800 | 1674 | 2.7 % | 97.0 % | 17.8 % | 79.2 % | 0.3 % | 2.5 % |
| s7 | qemu-startup | TIME LIMIT | 900 | 900 | 0.2 % | 99.4 % | 11.4 % | 88.0 % | 0.4 % | 0.2 % |
| s8 | rstan-to-pystan | TIME LIMIT | 1800 | 1800 | 25.6 % | 74.1 % | 14.1 % | 60.1 % | 0.3 % | 25.6 % |

Median agent: tools 13.6 % (max 37.2 %), model 97.0 %, own GPU part 15.2 %, waiting for the shared GPU 79.2 %; wall 1673.84 s.
Timed out: 3 agents; tools took 650.7 s of their 3900.0 s of limits (per agent p50 15.7 %, max 25.6 %; above 10 %: 2).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 2.26 | 0.12 | 29 turns; 75 of 321 turns have 2+ model-issued execs; 1.185 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 34.42 | 1.85 | 0.064 s x 539 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 0.0 | 0.0 | 0 of 12 calls >= 30 s are followed by a read-only turn; 2 long calls (240.0 s) ended in a timeout; run_background used 4 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (72.89 is spent) | 15 calls, 1356.3 s; 4 start a background job in the same call; in 5 (761.8 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 7.08 | 0.38 | 96 stat calls (10.03 s), 9 second reads (0.7 s) |
