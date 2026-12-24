# Tool wait of load_switches_p1

2 sessions, 111 relayed calls, tool wait 400.1 s = 24.8 % of the summed agent wall (1616.5 s). MEASURED unless marked.

Per-call fixed cost (ESTIMATED, p10 of dur_s of trivial calls (stat of one file, bare pwd/echo/ls)): 0.064 s (min 0.062, p50 0.073, p90 0.076, p99 0.078, max 0.078; n = 12, 0 above 1 s). Over all calls: 7.1 s = 1.8 % of tool wait.

| category | calls | of which runtime | total s | share | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| file | 48 | 27 | 3.5 | 0.9 % | 0.070 | 0.08 | 0.1 | 0.1 |
| search | 33 | 0 | 2.5 | 0.6 % | 0.075 | 0.08 | 0.1 | 0.1 |
| test | 17 | 0 | 392.1 | 98.0 % | 17.482 | 31.29 | 165.5 | 165.5 |
| script | 3 | 0 | 0.4 | 0.1 % | 0.122 | 0.23 | 0.2 | 0.2 |
| other | 10 | 0 | 1.6 | 0.4 % | 0.088 | 0.50 | 0.5 | 0.5 |
| all | 111 | | 400.1 | 100 % | 0.074 | 6.26 | 31.3 | 165.5 |
| start-up overhead inside the above (ESTIMATED) | 111 | | 7.1 | 1.8 % | | | | |

Ambiguous (two or more heavy categories in one call): 3 calls, 3.9 s = 1.0 % of tool wait. `sleep N` requested by the model inside any call: 0.0 s.
Ended by the harness's command timeout: 0 calls, 0 s; cut by the end of the session: 0 calls, 0 s; killed by the model's own `timeout`: 0 calls, 0 s.
Calls above 30 s: 3 (56.9 % of tool wait); above 120 s: 1 (41.4 %); top 1 % of calls (1): 41.4 % of tool wait.

| task | calls | tool wait s | share |
|---|---:|---:|---:|
| large-scale-text-editing | 37 | 393.6 | 98.4 % |
| mailman | 74 | 6.5 | 1.6 % |

Per agent, shares of its wall time. model = inside generate calls and rebuilds (MEASURED) = own GPU part (ledger gpu_row_share_s: its rows' part of the step time) + waiting for the shared GPU (DERIVED: model - own part; other agents' rows in the same steps, gaps between steps, host side).

| session | task | ended by | limit s | wall s | tools | model | own GPU part | waiting for the shared GPU | other | tools / limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1 | large-scale-text-editing | done | 1200 | 824 | 47.8 % | 52.2 % | 52.2 % | 0.0 % | 0.0 % | 32.8 % |
| s2 | mailman | budget | 1800 | 793 | 0.8 % | 99.2 % | 99.2 % | 0.1 % | 0.0 % | 0.4 % |

Median agent: tools 47.8 % (max 47.8 %), model 99.2 %, own GPU part 99.2 %, waiting for the shared GPU 0.1 %; wall 823.925 s.
Timed out: 0 agents; tools took 0 s of their 0 s of limits (per agent p50 -, max -; above 10 %: 0).

| change | saving s | % of tool wait | basis |
|---|---:|---:|---|
| (a) read-only calls of one turn in parallel (ARITHMETIC) | 0.71 | 0.18 | 10 turns; 23 of 71 turns have 2+ model-issued execs; 1.286 tool calls per turn |
| (b) persistent shell (ESTIMATED, upper bound) | 7.1 | 1.77 | 0.064 s x 111 calls |
| (c) asynchronous long calls (ARITHMETIC, upper bound) | 26.0 | 6.5 | 2 of 3 calls >= 30 s are followed by a read-only turn; 0 long calls (0.0 s) ended in a timeout; run_background used 0 times |
| (c2) `sleep N` waits issued by the model (MEASURED; saving unknown) | - | (0.0 is spent) | 0 calls, 0 s; 0 start a background job in the same call; in 0 (0 s) the awaited job had already ended |
| (e) runtime bookkeeping calls batched (ARITHMETIC) | 0.15 | 0.04 | 12 stat calls (0.85 s), 1 second reads (0.07 s) |
