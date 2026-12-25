# Tool wait of load_default_p16

16 sessions, 968 relayed calls, tool wait 1827.5 s = 6.5 % of the summed agent wall (28300.8 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.066 s (min 0.057, p50 0.073, p90 0.081, p99 1.101, max 1.413; n = 204, 3 above 1 s). Over all calls: 63.68 s = 3.5 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 585 | 396 | 47.2 | 2.6 % | 0.073 | 0.08 | 0.1 | 1.4 |
| search | 107 | 0 | 15.7 | 0.9 % | 0.078 | 0.13 | 0.9 | 4.8 |
| build | 18 | 0 | 841.4 | 46.0 % | 0.753 | 249.92 | 252.0 | 252.0 |
| test | 88 | 0 | 479.3 | 26.2 % | 0.242 | 22.20 | 45.1 | 45.1 |
| script | 75 | 0 | 16.7 | 0.9 % | 0.106 | 0.40 | 3.1 | 3.1 |
| network | 27 | 0 | 106.0 | 5.8 % | 2.656 | 9.82 | 14.4 | 14.4 |
| vm | 15 | 0 | 9.3 | 0.5 % | 0.089 | 0.52 | 7.5 | 7.5 |
| sleep | 11 | 0 | 287.6 | 15.7 % | 5.137 | 8.09 | 240.1 | 240.1 |
| other | 42 | 2 | 24.3 | 1.3 % | 0.105 | 0.83 | 8.5 | 8.5 |
| all | 968 | | 1827.5 | 100 % | 0.076 | 0.57 | 29.1 | 252.0 |
| start-up overhead inside the above (ESTIMATED) | 968 | | 63.7 | 3.5 % | | | | |

Ambiguous (two or more heavy categories in one call): 22 calls, 123.6 s = 6.8 % of tool wait. `sleep N` requested by the model inside any call: 308.1 s.
Ended by the harness's command timeout: 0 calls, 0 s; cut by the end of the session: 1 calls, 36.03 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 9 (66.8 % of tool wait); above 120 s: 4 (52.7 %); top 1 % of calls (9): 66.8 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| custom-memory-heap-crash | 100 | 24.3 | 1.3 % |
| dna-assembly | 149 | 36.9 | 2.0 % |
| fix-ocaml-gc | 215 | 1135.7 | 62.1 % |
| install-windows-3.11 | 183 | 128.9 | 7.1 % |
| large-scale-text-editing | 33 | 302.3 | 16.5 % |
| mailman | 119 | 85.1 | 4.7 % |
| qemu-startup | 67 | 57.5 | 3.1 % |
| rstan-to-pystan | 102 | 56.6 | 3.1 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.7 % | 99.0 % | 6.6 % | 92.5 % | 0.2 % | 0.7 % |
| s2 | dna-assembly | TIME LIMIT | 1800 | 1800 | 1.0 % | 98.9 % | 6.2 % | 92.7 % | 0.1 % | 1.0 % |
| s3 | fix-ocaml-gc | budget | 3600 | 2646 | 19.9 % | 80.0 % | 14.9 % | 65.1 % | 0.1 % | 14.6 % |
| s4 | install-windows-3.11 | budget | 3600 | 2332 | 4.2 % | 95.6 % | 10.6 % | 85.0 % | 0.2 % | 2.7 % |
| s5 | large-scale-text-editing | done | 1200 | 1058 | 11.3 % | 88.3 % | 3.4 % | 84.9 % | 0.4 % | 10.0 % |
| s6 | mailman | TIME LIMIT | 1800 | 1800 | 0.5 % | 99.2 % | 10.4 % | 88.8 % | 0.4 % | 0.5 % |
| s7 | qemu-startup | TIME LIMIT | 900 | 900 | 0.5 % | 99.1 % | 4.7 % | 94.4 % | 0.4 % | 0.5 % |
| s8 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.6 % | 99.1 % | 7.3 % | 91.8 % | 0.3 % | 0.6 % |
| s9 | rstan-to-pystan | TIME LIMIT | 1800 | 1800 | 2.2 % | 97.5 % | 7.0 % | 90.5 % | 0.3 % | 2.2 % |
| s10 | dna-assembly | TIME LIMIT | 1800 | 1800 | 1.1 % | 98.8 % | 7.0 % | 91.8 % | 0.1 % | 1.1 % |
| s11 | large-scale-text-editing | TIME LIMIT | 1200 | 1200 | 15.2 % | 84.5 % | 3.2 % | 81.3 % | 0.3 % | 15.2 % |
| s12 | install-windows-3.11 | budget | 3600 | 2285 | 1.3 % | 98.5 % | 10.8 % | 87.7 % | 0.2 % | 0.8 % |
| s13 | fix-ocaml-gc | budget | 3600 | 2582 | 23.6 % | 76.1 % | 18.7 % | 57.3 % | 0.3 % | 16.9 % |
| s14 | mailman | TIME LIMIT | 1800 | 1800 | 4.3 % | 95.3 % | 7.5 % | 87.8 % | 0.4 % | 4.3 % |
| s15 | rstan-to-pystan | TIME LIMIT | 1800 | 1800 | 0.9 % | 98.6 % | 9.9 % | 88.7 % | 0.5 % | 0.9 % |
| s16 | qemu-startup | TIME LIMIT | 900 | 900 | 5.8 % | 93.7 % | 3.7 % | 90.1 % | 0.4 % | 5.8 % |

Median agent: tools 2.2 % (max 23.6 %), model 98.5 %, own GPU part 7.3 %, waiting for the shared GPU 88.8 %; wall 1799.746 s.
Timed out: 11 agents; tools took 443.0 s of their 17400.0 s of limits (per agent p50 1.0 %, max 15.2 %; above 10 %: 1).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 5.14 | 0.28 | 63 turns; 163 of 523 turns have 2+ model-issued execs; 1.271 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 63.68 | 3.48 | 0.066 s x 968 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 107.3 | 5.87 | 3 of 9 calls >= 30 s are followed by a read-only turn; 0 long calls (0.0 s) ended in a timeout; run_background used 2 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (15.74 is spent) | 11 calls, 287.6 s; 2 start a background job in the same call; in 3 (249.3 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 13.0 | 0.71 | 204 stat calls (19.41 s), 19 second reads (1.38 s) |
