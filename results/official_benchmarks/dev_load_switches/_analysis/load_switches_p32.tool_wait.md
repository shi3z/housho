# Tool wait of load_switches_p32

27 sessions, 1231 relayed calls, tool wait 2825.2 s = 5.6 % of the summed agent wall (50827.6 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.065 s (min 0.052, p50 0.073, p90 0.086, p99 1.498, max 1.698; n = 224, 7 above 1 s). Over all calls: 79.69 s = 2.8 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 764 | 486 | 71.7 | 2.5 % | 0.073 | 0.08 | 0.7 | 1.7 |
| search | 140 | 0 | 12.5 | 0.4 % | 0.076 | 0.11 | 0.3 | 0.6 |
| build | 26 | 0 | 47.5 | 1.7 % | 0.744 | 4.81 | 16.6 | 16.6 |
| test | 98 | 0 | 663.2 | 23.5 % | 0.298 | 21.84 | 120.0 | 120.0 |
| script | 55 | 0 | 18.5 | 0.7 % | 0.105 | 0.40 | 8.1 | 8.1 |
| network | 59 | 0 | 968.4 | 34.3 % | 1.659 | 11.86 | 550.4 | 550.4 |
| vm | 28 | 0 | 12.7 | 0.5 % | 0.083 | 0.46 | 9.0 | 9.0 |
| sleep | 17 | 0 | 1017.8 | 36.0 % | 12.745 | 180.10 | 180.2 | 180.2 |
| other | 44 | 6 | 12.9 | 0.5 % | 0.083 | 0.78 | 1.3 | 1.3 |
| all | 1231 | | 2825.2 | 100 % | 0.076 | 0.74 | 42.4 | 550.4 |
| start-up overhead inside the above (ESTIMATED) | 1231 | | 79.7 | 2.8 % | | | | |

Ambiguous (two or more heavy categories in one call): 55 calls, 815.3 s = 28.9 % of tool wait. `sleep N` requested by the model inside any call: 1013.2 s.
Ended by the harness's command timeout: 1 calls, 120.01 s; cut by the end of the session: 2 calls, 33.3 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 16 (70.1 % of tool wait); above 120 s: 7 (49.3 %); top 1 % of calls (12): 64.7 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| custom-memory-heap-crash | 153 | 20.1 | 0.7 % |
| dna-assembly | 130 | 177.4 | 6.3 % |
| fix-ocaml-gc | 404 | 1081.8 | 38.3 % |
| install-windows-3.11 | 268 | 276.9 | 9.8 % |
| large-scale-text-editing | 38 | 497.1 | 17.6 % |
| mailman | 113 | 13.5 | 0.5 % |
| qemu-startup | 27 | 2.2 | 0.1 % |
| rstan-to-pystan | 98 | 756.3 | 26.8 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.3 % | 99.6 % | 3.9 % | 95.6 % | 0.2 % | 0.3 % |
| s2 | dna-assembly | TIME LIMIT | 1800 | 1799 | 7.3 % | 92.4 % | 3.2 % | 89.3 % | 0.2 % | 7.3 % |
| s3 | fix-ocaml-gc | budget | 3600 | 2938 | 14.1 % | 85.6 % | 10.8 % | 74.8 % | 0.2 % | 11.5 % |
| s4 | large-scale-text-editing | TIME LIMIT | 1200 | 1199 | 10.8 % | 88.6 % | 1.8 % | 86.8 % | 0.6 % | 10.8 % |
| s5 | mailman | TIME LIMIT | 1800 | 1799 | 0.2 % | 99.5 % | 4.3 % | 95.2 % | 0.3 % | 0.2 % |
| s6 | install-windows-3.11 | budget | 3600 | 2666 | 3.5 % | 96.2 % | 7.8 % | 88.4 % | 0.4 % | 2.6 % |
| s7 | qemu-startup | TIME LIMIT | 900 | 899 | 0.1 % | 99.6 % | 2.2 % | 97.5 % | 0.3 % | 0.1 % |
| s8 | rstan-to-pystan | TIME LIMIT | 1800 | 1799 | 35.2 % | 64.6 % | 2.7 % | 61.9 % | 0.3 % | 35.1 % |
| s9 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1799 | 0.3 % | 99.3 % | 3.6 % | 95.6 % | 0.5 % | 0.3 % |
| s10 | dna-assembly | TIME LIMIT | 1800 | 1799 | 1.0 % | 98.7 % | 4.0 % | 94.7 % | 0.3 % | 1.0 % |
| s11 | fix-ocaml-gc | budget | 3600 | 2896 | 11.1 % | 88.6 % | 10.4 % | 78.2 % | 0.3 % | 8.9 % |
| s12 | install-windows-3.11 | budget | 3600 | 2661 | 3.2 % | 96.4 % | 7.2 % | 89.2 % | 0.4 % | 2.4 % |
| s13 | large-scale-text-editing | TIME LIMIT | 1200 | 1199 | 19.1 % | 80.4 % | 1.7 % | 78.7 % | 0.5 % | 19.1 % |
| s14 | mailman | TIME LIMIT | 1800 | 1799 | 0.3 % | 99.5 % | 5.1 % | 94.4 % | 0.2 % | 0.3 % |
| s15 | rstan-to-pystan | TIME LIMIT | 1800 | 1799 | 2.9 % | 96.8 % | 5.0 % | 91.8 % | 0.2 % | 2.9 % |
| s16 | qemu-startup | TIME LIMIT | 900 | 900 | 0.1 % | 99.6 % | 2.3 % | 97.3 % | 0.3 % | 0.1 % |
| s17 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1799 | 0.3 % | 99.3 % | 3.6 % | 95.7 % | 0.4 % | 0.3 % |
| s18 | dna-assembly | TIME LIMIT | 1800 | 1799 | 0.8 % | 98.9 % | 4.8 % | 94.2 % | 0.3 % | 0.8 % |
| s19 | fix-ocaml-gc | budget | 3600 | 2605 | 1.3 % | 98.6 % | 11.3 % | 87.3 % | 0.1 % | 0.9 % |
| s20 | install-windows-3.11 | budget | 3600 | 2683 | 3.7 % | 96.0 % | 6.7 % | 89.2 % | 0.3 % | 2.8 % |
| s21 | large-scale-text-editing | TIME LIMIT | 1200 | 1200 | 11.5 % | 88.2 % | 1.8 % | 86.4 % | 0.3 % | 11.5 % |
| s22 | mailman | TIME LIMIT | 1800 | 1800 | 0.3 % | 99.5 % | 4.9 % | 94.7 % | 0.2 % | 0.3 % |
| s23 | rstan-to-pystan | TIME LIMIT | 1800 | 1800 | 4.0 % | 95.8 % | 3.7 % | 92.0 % | 0.3 % | 3.9 % |
| s24 | qemu-startup | TIME LIMIT | 900 | 900 | 0.1 % | 99.5 % | 2.7 % | 96.8 % | 0.4 % | 0.1 % |
| s25 | dna-assembly | TIME LIMIT | 1800 | 1800 | 0.8 % | 99.0 % | 4.4 % | 94.6 % | 0.2 % | 0.8 % |
| s26 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.3 % | 99.4 % | 3.8 % | 95.6 % | 0.3 % | 0.3 % |
| s27 | fix-ocaml-gc | budget | 3600 | 2891 | 10.8 % | 89.0 % | 10.1 % | 79.0 % | 0.2 % | 8.6 % |

Median agent: tools 1.3 % (max 35.2 %), model 98.6 %, own GPU part 4.0 %, waiting for the shared GPU 92.0 %; wall 1799.4 s.
Timed out: 20 agents; tools took 1466.5 s of their 31500.0 s of limits (per agent p50 0.8 %, max 35.1 %; above 10 %: 4).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 5.74 | 0.2 | 77 turns; 207 of 689 turns have 2+ model-issued execs; 1.26 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 79.69 | 2.82 | 0.065 s x 1231 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 42.4 | 1.5 | 1 of 16 calls >= 30 s are followed by a read-only turn; 1 long calls (120.0 s) ended in a timeout; run_background used 6 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (36.03 is spent) | 17 calls, 1017.8 s; 6 start a background job in the same call; in 6 (588.6 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 20.59 | 0.73 | 224 stat calls (27.35 s), 31 second reads (2.41 s) |
