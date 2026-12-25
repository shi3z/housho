# Tool wait of load_default_p32

27 sessions, 1213 relayed calls, tool wait 1111.2 s = 2.1 % of the summed agent wall (52025.7 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.065 s (min 0.056, p50 0.072, p90 0.081, p99 1.603, max 1.803; n = 237, 5 above 1 s). Over all calls: 78.57 s = 7.1 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 757 | 479 | 169.6 | 15.3 % | 0.073 | 0.08 | 0.9 | 98.7 |
| search | 174 | 0 | 19.9 | 1.8 % | 0.075 | 0.12 | 1.3 | 2.4 |
| build | 28 | 0 | 38.1 | 3.4 % | 0.761 | 5.06 | 5.4 | 5.4 |
| test | 71 | 0 | 283.4 | 25.5 % | 0.221 | 17.70 | 24.9 | 24.9 |
| script | 66 | 0 | 147.9 | 13.3 % | 0.145 | 0.60 | 120.0 | 120.0 |
| network | 48 | 0 | 140.7 | 12.7 % | 0.500 | 10.15 | 20.1 | 20.1 |
| vm | 22 | 0 | 46.3 | 4.2 % | 0.097 | 0.59 | 36.3 | 36.3 |
| sleep | 10 | 0 | 251.2 | 22.6 % | 20.709 | 90.18 | 90.2 | 90.2 |
| other | 37 | 5 | 14.2 | 1.3 % | 0.084 | 0.78 | 4.0 | 4.0 |
| all | 1213 | | 1111.2 | 100 % | 0.075 | 0.49 | 21.3 | 120.0 |
| start-up overhead inside the above (ESTIMATED) | 1213 | | 78.6 | 7.1 % | | | | |

Ambiguous (two or more heavy categories in one call): 53 calls, 90.8 s = 8.2 % of tool wait. `sleep N` requested by the model inside any call: 244.0 s.
Ended by the harness's command timeout: 1 calls, 120.01 s; cut by the end of the session: 1 calls, 19.14 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 6 (39.4 % of tool wait); above 120 s: 1 (10.8 %); top 1 % of calls (12): 52.1 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| custom-memory-heap-crash | 163 | 25.2 | 2.3 % |
| dna-assembly | 140 | 47.9 | 4.3 % |
| fix-ocaml-gc | 385 | 235.5 | 21.2 % |
| install-windows-3.11 | 258 | 294.1 | 26.5 % |
| large-scale-text-editing | 32 | 228.6 | 20.6 % |
| mailman | 114 | 13.3 | 1.2 % |
| qemu-startup | 29 | 222.1 | 20.0 % |
| rstan-to-pystan | 92 | 44.5 | 4.0 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.2 % | 99.8 % | 4.3 % | 95.5 % | 0.0 % | 0.2 % |
| s2 | dna-assembly | TIME LIMIT | 1800 | 1800 | 0.7 % | 99.0 % | 6.1 % | 93.0 % | 0.3 % | 0.7 % |
| s3 | install-windows-3.11 | budget | 3600 | 2910 | 1.9 % | 97.7 % | 7.7 % | 90.1 % | 0.4 % | 1.5 % |
| s4 | fix-ocaml-gc | budget | 3600 | 2905 | 0.5 % | 99.3 % | 9.8 % | 89.4 % | 0.2 % | 0.4 % |
| s5 | mailman | TIME LIMIT | 1800 | 1799 | 0.3 % | 99.5 % | 4.9 % | 94.5 % | 0.2 % | 0.3 % |
| s6 | large-scale-text-editing | TIME LIMIT | 1200 | 1199 | 9.6 % | 90.1 % | 1.7 % | 88.4 % | 0.3 % | 9.6 % |
| s7 | qemu-startup | TIME LIMIT | 900 | 899 | 11.2 % | 88.5 % | 2.5 % | 85.9 % | 0.3 % | 11.2 % |
| s8 | rstan-to-pystan | TIME LIMIT | 1800 | 1799 | 0.8 % | 98.9 % | 3.6 % | 95.3 % | 0.3 % | 0.8 % |
| s9 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1799 | 0.4 % | 99.4 % | 5.3 % | 94.2 % | 0.1 % | 0.4 % |
| s10 | dna-assembly | TIME LIMIT | 1800 | 1799 | 0.7 % | 98.8 % | 4.2 % | 94.7 % | 0.5 % | 0.7 % |
| s11 | fix-ocaml-gc | budget | 3600 | 2905 | 0.5 % | 99.2 % | 9.8 % | 89.4 % | 0.3 % | 0.4 % |
| s12 | install-windows-3.11 | budget | 3600 | 2992 | 6.8 % | 92.9 % | 8.5 % | 84.5 % | 0.2 % | 5.7 % |
| s13 | large-scale-text-editing | TIME LIMIT | 1200 | 1199 | 3.8 % | 96.0 % | 1.8 % | 94.2 % | 0.3 % | 3.8 % |
| s14 | mailman | TIME LIMIT | 1800 | 1799 | 0.2 % | 99.5 % | 4.2 % | 95.3 % | 0.3 % | 0.2 % |
| s15 | qemu-startup | TIME LIMIT | 900 | 899 | 13.4 % | 86.2 % | 2.4 % | 83.8 % | 0.4 % | 13.4 % |
| s16 | rstan-to-pystan | TIME LIMIT | 1800 | 1800 | 0.8 % | 98.9 % | 3.1 % | 95.8 % | 0.3 % | 0.8 % |
| s17 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.4 % | 99.4 % | 4.3 % | 95.2 % | 0.2 % | 0.4 % |
| s18 | dna-assembly | TIME LIMIT | 1800 | 1800 | 0.7 % | 99.1 % | 2.7 % | 96.4 % | 0.2 % | 0.7 % |
| s19 | fix-ocaml-gc | budget | 3600 | 3046 | 5.6 % | 94.3 % | 11.1 % | 83.1 % | 0.2 % | 4.7 % |
| s20 | large-scale-text-editing | TIME LIMIT | 1200 | 1201 | 5.7 % | 93.8 % | 1.7 % | 92.1 % | 0.5 % | 5.7 % |
| s21 | install-windows-3.11 | budget | 3600 | 2909 | 1.2 % | 98.5 % | 6.6 % | 91.9 % | 0.3 % | 1.0 % |
| s22 | mailman | TIME LIMIT | 1800 | 1800 | 0.2 % | 99.6 % | 4.4 % | 95.2 % | 0.2 % | 0.2 % |
| s23 | qemu-startup | TIME LIMIT | 900 | 900 | 0.1 % | 99.8 % | 3.4 % | 96.4 % | 0.1 % | 0.1 % |
| s24 | custom-memory-heap-crash | TIME LIMIT | 1800 | 1800 | 0.4 % | 99.4 % | 5.0 % | 94.3 % | 0.2 % | 0.4 % |
| s25 | rstan-to-pystan | TIME LIMIT | 1800 | 1800 | 0.9 % | 98.9 % | 3.6 % | 95.3 % | 0.3 % | 0.9 % |
| s26 | fix-ocaml-gc | done | 3600 | 2867 | 1.3 % | 98.4 % | 9.2 % | 89.1 % | 0.4 % | 1.0 % |
| s27 | dna-assembly | TIME LIMIT | 1800 | 1800 | 0.6 % | 99.1 % | 2.9 % | 96.2 % | 0.3 % | 0.6 % |

Median agent: tools 0.7 % (max 13.4 %), model 98.9 %, own GPU part 4.3 %, waiting for the shared GPU 94.2 %; wall 1799.703 s.
Timed out: 20 agents; tools took 581.6 s of their 31500.0 s of limits (per agent p50 0.7 %, max 13.4 %; above 10 %: 2).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 5.79 | 0.52 | 80 turns; 179 of 700 turns have 2+ model-issued execs; 1.248 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 78.57 | 7.07 | 0.065 s x 1213 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 0.0 | 0.0 | 0 of 6 calls >= 30 s are followed by a read-only turn; 1 long calls (120.0 s) ended in a timeout; run_background used 5 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (22.6 is spent) | 10 calls, 251.2 s; 4 start a background job in the same call; in 1 (3.1 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 21.74 | 1.96 | 237 stat calls (28.08 s), 31 second reads (2.18 s) |
