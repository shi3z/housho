# Tool wait of load_default_p1

2 sessions, 126 relayed calls, tool wait 1017.4 s = 49.2 % of the summed agent wall (2066.9 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.062 s (min 0.061, p50 0.072, p90 0.077, p99 0.079, max 0.079; n = 23, 0 above 1 s). Over all calls: 7.8 s = 0.8 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 79 | 59 | 5.7 | 0.6 % | 0.072 | 0.08 | 0.1 | 0.1 |
| search | 19 | 0 | 1.5 | 0.1 % | 0.076 | 0.10 | 0.1 | 0.1 |
| test | 12 | 0 | 993.7 | 97.7 % | 22.765 | 254.51 | 258.6 | 258.6 |
| script | 3 | 0 | 0.3 | 0.0 % | 0.115 | 0.14 | 0.1 | 0.1 |
| sleep | 3 | 0 | 11.3 | 1.1 % | 2.363 | 6.71 | 6.7 | 6.7 |
| other | 10 | 0 | 4.9 | 0.5 % | 0.441 | 1.90 | 1.9 | 1.9 |
| all | 126 | | 1017.4 | 100 % | 0.075 | 1.90 | 254.5 | 258.6 |
| start-up overhead inside the above (ESTIMATED) | 126 | | 7.8 | 0.8 % | | | | |

Ambiguous (two or more heavy categories in one call): 2 calls, 0.3 s = 0.0 % of tool wait. `sleep N` requested by the model inside any call: 8.0 s.
Ended by the harness's command timeout: 0 calls, 0 s; cut by the end of the session: 1 calls, 126.28 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 5 (92.0 % of tool wait); above 120 s: 4 (87.9 %); top 1 % of calls (1): 25.4 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| large-scale-text-editing | 11 | 93.5 | 9.2 % |
| mailman | 115 | 924.0 | 90.8 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | large-scale-text-editing | done | 1200 | 267 | 35.0 % | 65.0 % | 65.0 % | 0.0 % | 0.0 % | 7.8 % |
| s2 | mailman | TIME LIMIT | 1800 | 1800 | 51.3 % | 48.7 % | 48.7 % | 0.0 % | 0.0 % | 51.3 % |

Median agent: tools 51.3 % (max 51.3 %), model 65.0 %, own GPU part 65.0 %, waiting for the shared GPU 0.0 %; wall 1799.938 s.
Timed out: 1 agents; tools took 924.0 s of their 1800.0 s of limits (per agent p50 51.3 %, max 51.3 %; above 10 %: 1).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 0.39 | 0.04 | 6 turns; 17 of 69 turns have 2+ model-issued execs; 1.113 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 7.8 | 0.77 | 0.062 s x 126 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 38.1 | 3.75 | 1 of 5 calls >= 30 s are followed by a read-only turn; 0 long calls (0.0 s) ended in a timeout; run_background used 0 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (1.11 is spent) | 3 calls, 11.3 s; 0 start a background job in the same call; in 0 (0 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 0.72 | 0.07 | 23 stat calls (1.63 s), 2 second reads (0.14 s) |
