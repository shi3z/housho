# Tool wait: what it is made of, and what the runtime could take out of it

Log analysis only (no run was made). Jobs: `results/official_benchmarks/dev_load_switches/load_{default,switches}_p{1,8,16,32}` (Terminal-Bench pilot, mode D, 8 tasks; the 1-agent jobs ran 2 tasks: large-scale-text-editing and mailman). Script: `scripts/tool_wait_breakdown.py <job dir> [...]`; outputs in `results/official_benchmarks/dev_load_switches/_analysis/`: `<job>.tool_wait.{json,md}` (with the per-agent table), `tool_wait_compare.{json,md}`, `tool_wait_calls.csv` (all 5,602 calls with their classification). Everything is MEASURED from the logs unless marked ESTIMATED or ARITHMETIC.

## Headline

- With 16 to 32 agents tools are **not** what fills an agent's time limit. In `default_p32` the median agent spends 0.7 % of its life in tools and 98.9 % inside model calls, of which its own part of the GPU step time is 4.3 % of its life; the 20 agents that hit the limit spent 582 s of their 31,500 s of limits in tools (1.8 %; per agent median 0.7 %, max 13.4 %). No change to tool execution can recover more than that. The timeouts follow from sharing the GPU.
- Tool wait matters at low concurrency: 49.2 % of agent wall with 1 agent (one agent: 924 s of its 1,800 s limit), 14.2 % with 8.
- It is concentrated in a few long calls: the top 1 % of calls hold 25 to 67 % of it, calls above 30 s hold 39 to 92 %. The largest controllable part is fixed `sleep N` issued by the model while it waits for its own background job (16 to 73 % of tool wait in the 8- to 32-agent jobs).
- Host CPU contention between containers is not visible: the same command in the same task takes 1.00 to 1.07 times as long with 27 containers as with 1 or 8; the fixed cost of a call is 0.062 to 0.066 s in every job.
- The relay has no polling interval. Its fixed cost (ESTIMATED 0.065 s per call) is 0.8 to 7.1 % of tool wait.

## 1. What `dur_s` covers

`dur_s` is taken on the server, in the relay lambda of `src/server/serve.cpp:375-398`: `t0` (376) is read when the agent thread enters the relay, before it queues the request (382); the thread then blocks on the session's condition variable (386) until `POST /result` stores the answer and notifies (`serve.cpp:809-820`); `dt` (389) is added to `exec_s`, and the trace entry (392) carries `t` = `t0` minus session start. The interval therefore contains, in order:

1. hand-over to the harness: `GET /next?wait=20` is a long poll on the same condition variable (`serve.cpp:790-806`), so a waiting harness is woken at once; `benchmarks/harness/housho_client.py:92` issues it through `loop.run_in_executor` (66) with a new TCP connection per request (`_call`, 13-17: urllib, no keep-alive);
2. `execute()` in `benchmarks/harness/housho_harbor.py:136-139` -> harbor `environment.exec` -> one `docker compose --project-name ... exec` process per call (harbor `environments/docker/docker.py:1399`, `1447`, `asyncio.create_subprocess_exec` at 776), which starts `bash -c` in the container; the command itself;
3. collection of stdout+stderr, cut to the last 200,000 characters (`housho_harbor.py:139`), JSON, `POST /result` (`housho_client.py:80`, again a thread hop and a new connection), wake-up of the agent thread.

Not in `dur_s`: the agent's own work around the call (tool parsing, memory writes). Not separable with the current logs: 1 + 3 (round trip), the start of `docker compose exec`, the shell start and the command's own run time: there is no timestamp inside the interval, on either side. One model tool call can be several relayed calls: `read_file` is a read (`agent.cpp:398-401`), a second read of the same file by the runtime's file view (`touch_file`, `agent.cpp:2466`) and a `stat` (2472); `write_file` is `mkdir`+truncate, one `printf | base64 -d` per 60,000 characters (`agent.cpp:413-424`), a read back and a `stat`; every turn that builds the working memory runs one `stat` per kept file (`agent.cpp:2486-2489`). These appear in the trace as calls of origin `runtime` (34 to 44 % of all calls in the 8- to 32-agent jobs).

Calls that end without a result: exit -1 with `environment error: Command timed out after N seconds` (harbor's timeout of the command, default 120 s from `run_timeout_s`, `serve.cpp:370`; harbor then terminates the `docker compose exec` client, `docker.py:833`, `941-948` -- whether the process inside the container dies with it was not checked) and exit -1 with `no answer from the harness` (the trial's time limit cancelled the session while the call was pending).

## 2. Classification

Rules are the regex table `RULES` in the script (first match on the first word of a segment). A command is cut at `&& || ; | &` and newlines after heredoc bodies and quoted strings are blanked; wrappers (`cd`, `VAR=`, `timeout N`, `nohup`, `time`, ...) are skipped; a segment or `( ... )` group ended by `&` is background and does not count. The call gets the highest-ranked category among its foreground segments (vm > network > build > test > script > other > sleep > search > file), except that a call whose `sleep N` arguments add up to at least half of its `dur_s` is `sleep`. `test` includes running the program or script under test (`python3 x.py`, `./prog`, `vim -Es`); `script` is inline code (`python3 -c`, `python3 - <<EOF`); `file` includes inspection commands (`ps`, `nproc`, `mdir`, ...) and all runtime calls. AMBIGUOUS = two or more of the heavy categories (vm, network, build, test, script, sleep, other) in the foreground. The start-up overhead is not a class of calls but a part of every call: ESTIMATED as the 10th percentile of `dur_s` of the cheapest calls of the job (the runtime's `stat -c '%s %Y' -- <one file>`, 16 bytes of output; n = 12 to 237 per job), summed as min(dur_s, estimate) over all calls. It is contained in the category figures, not added to them.

Total seconds (share of the job's tool wait in %):

| job | agents | calls | tool wait s | % of agent wall | file | search | build | test | script | network | vm | sleep | other | start-up (EST) | ambiguous |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| def_p1 | 2 | 126 | 1017 | 49.2 | 6 (1) | 1 (0) | 0 (0) | 994 (98) | 0 (0) | 0 (0) | 0 (0) | 11 (1) | 5 (0) | 8 (0.8) | 0.0 % |
| def_p8 | 8 | 539 | 1861 | 14.2 | 26 (1) | 5 (0) | 9 (0) | 383 (21) | 15 (1) | 62 (3) | 1 (0) | 1356 (73) | 4 (0) | 34 (1.8) | 9.2 % |
| def_p16 | 16 | 968 | 1828 | 6.5 | 47 (3) | 16 (1) | 841 (46) | 479 (26) | 17 (1) | 106 (6) | 9 (0) | 288 (16) | 24 (1) | 64 (3.5) | 6.8 % |
| def_p32 | 27 | 1213 | 1111 | 2.1 | 170 (15) | 20 (2) | 38 (3) | 283 (26) | 148 (13) | 141 (13) | 46 (4) | 251 (23) | 14 (1) | 79 (7.1) | 8.2 % |
| sw_p1 | 2 | 111 | 400 | 24.8 | 3 (1) | 3 (1) | 0 (0) | 392 (98) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 2 (0) | 7 (1.8) | 1.0 % |
| sw_p8 | 8 | 597 | 1102 | 9.0 | 30 (3) | 10 (1) | 247 (22) | 356 (32) | 7 (1) | 32 (3) | 9 (1) | 401 (36) | 11 (1) | 39 (3.5) | 4.7 % |
| sw_p16 | 16 | 817 | 2217 | 8.0 | 39 (2) | 12 (0) | 261 (12) | 522 (24) | 193 (9) | 182 (8) | 45 (2) | 952 (43) | 10 (0) | 53 (2.4) | 5.7 % |
| sw_p32 | 27 | 1231 | 2825 | 5.6 | 72 (2) | 13 (0) | 47 (2) | 663 (24) | 18 (1) | 968 (34) | 13 (0) | 1018 (36) | 13 (0) | 80 (2.8) | 28.9 % |

The 32-agent jobs have 27 sessions: 5 of 32 trials failed before the agent started (`docker compose up`: "all predefined address pools have been fully subnetted"). `def_p1`'s 1,017 s is the sum of `exec_s`; the 891 s of `load_default_p1.time_budget.md` is the part of it during which the GPU was idle. `sw_p32`'s ambiguity is one call (`apt-get update && apt-get install g++ ...; g++ ...`, 550 s, classed network).

Per call, the 1- and the 32-agent job (seconds):

| job | category | calls | total s | share % | p50 | p90 | p99 | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| def_p1 | file | 79 | 5.7 | 0.6 | 0.072 | 0.08 | 0.1 | 0.1 |
| def_p1 | search | 19 | 1.5 | 0.1 | 0.076 | 0.10 | 0.1 | 0.1 |
| def_p1 | test | 12 | 993.7 | 97.7 | 22.765 | 254.51 | 258.6 | 258.6 |
| def_p1 | script | 3 | 0.3 | 0.0 | 0.115 | 0.14 | 0.1 | 0.1 |
| def_p1 | sleep | 3 | 11.3 | 1.1 | 2.363 | 6.71 | 6.7 | 6.7 |
| def_p1 | other | 10 | 4.9 | 0.5 | 0.441 | 1.90 | 1.9 | 1.9 |
| def_p1 | all | 126 | 1017.4 | 100 | 0.075 | 1.90 | 254.5 | 258.6 |
| def_p32 | file | 757 | 169.6 | 15.3 | 0.073 | 0.08 | 0.9 | 98.7 |
| def_p32 | search | 174 | 19.9 | 1.8 | 0.075 | 0.12 | 1.3 | 2.4 |
| def_p32 | build | 28 | 38.1 | 3.4 | 0.761 | 5.06 | 5.4 | 5.4 |
| def_p32 | test | 71 | 283.4 | 25.5 | 0.221 | 17.70 | 24.9 | 24.9 |
| def_p32 | script | 66 | 147.9 | 13.3 | 0.145 | 0.60 | 120.0 | 120.0 |
| def_p32 | network | 48 | 140.7 | 12.7 | 0.500 | 10.15 | 20.1 | 20.1 |
| def_p32 | vm | 22 | 46.3 | 4.2 | 0.097 | 0.59 | 36.3 | 36.3 |
| def_p32 | sleep | 10 | 251.2 | 22.6 | 20.709 | 90.18 | 90.2 | 90.2 |
| def_p32 | other | 37 | 14.2 | 1.3 | 0.084 | 0.78 | 4.0 | 4.0 |
| def_p32 | all | 1213 | 1111.2 | 100 | 0.075 | 0.49 | 21.3 | 120.0 |

`def_p1` is four runs of the agent's own `python3 test_extra.py` in mailman (254.5, 254.5, 258.6 s and 126.3 s cut by the time limit). The 98.7 s `file` call of `def_p32` is `od -A d -c alpine.iso | sed -n '1,40p'` (od walks the whole ISO).

Shape of the distribution, timeouts and sleeps:

| job | fixed cost per call s, p10 (min / p50 / p99) | calls > 30 s (share) | calls > 120 s (share) | top 1 % of calls | harbor command timeout | cut by session end | sleep calls: n, s | of them, awaited job had ended: n, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| def_p1 | 0.062 (0.061 / 0.072 / 0.079) | 5 (92 %) | 4 (88 %) | 25 % | 0, 0 s | 1, 126 s | 3, 11 | 0, 0 |
| def_p8 | 0.064 (0.059 / 0.072 / 1.601) | 12 (78 %) | 6 (52 %) | 45 % | 2, 240 s | 0, 0 s | 15, 1356 | 5, 762 |
| def_p16 | 0.066 (0.057 / 0.073 / 1.101) | 9 (67 %) | 4 (53 %) | 67 % | 0, 0 s | 1, 36 s | 11, 288 | 3, 249 |
| def_p32 | 0.065 (0.056 / 0.072 / 1.603) | 6 (39 %) | 1 (11 %) | 52 % | 1, 120 s | 1, 19 s | 10, 251 | 1, 3 |
| sw_p1 | 0.064 (0.062 / 0.073 / 0.078) | 3 (57 %) | 1 (41 %) | 41 % | 0, 0 s | 0, 0 s | 0, 0 | 0, 0 |
| sw_p8 | 0.065 (0.053 / 0.072 / 0.897) | 9 (78 %) | 4 (55 %) | 64 % | 1, 120 s | 2, 163 s | 9, 401 | 1, 100 |
| sw_p16 | 0.065 (0.050 / 0.072 / 1.501) | 17 (75 %) | 5 (46 %) | 57 % | 0, 0 s | 1, 148 s | 17, 952 | 5, 498 |
| sw_p32 | 0.065 (0.052 / 0.073 / 1.498) | 16 (70 %) | 7 (49 %) | 65 % | 1, 120 s | 2, 33 s | 17, 1018 | 6, 589 |

No call was killed by a `timeout N` of the model's own (exit 124/137). The p99 of the fixed cost (0.9 to 1.6 s) is 30 `stat` calls above 0.3 s; 29 of them are in fix-ocaml-gc sessions while that session's own background `make -j24` runs (the task has `cpus = 1`), in the 8-agent jobs as much as in the 32-agent jobs: the container's own CPU limit, not the relay and not other containers. "Awaited job had ended" = the output after the sleep carries the job's exit marker (`EXIT=0`, `exit=0`): the sleep overshot by an unknown amount between 0 and N.

## 3. Effect of concurrency on call durations (24 cores; 27 containers in the 32-agent jobs)

Ratio to the base job, tasks present in both only. "Exact" = same task and same command text in both jobs (median per command in each job, then the median of the ratios); light = under 1 s in the base job, heavy = 1 s or more.

| base -> job | common tasks | fixed cost s | file p50 ratio | search p50 ratio | exact light pairs: n, ratio p50 (p10..p90) | exact heavy pairs: n, ratio p50, s base -> job |
|---|---:|---|---:|---:|---|---|
| def_p1 -> def_p8 | 2 | 0.062 -> 0.067 | 1.07 | 1.01 | 10, 1.08 (0.99..1.17) | 2, 1.03, 28.0 -> 28.6 |
| def_p1 -> def_p16 | 2 | 0.062 -> 0.066 | 1.01 | 0.99 | 13, 0.99 (0.89..1.12) | 3, 1.01, 34.5 -> 28.5 |
| def_p1 -> def_p32 | 2 | 0.062 -> 0.066 | 1.04 | 0.99 | 12, 1.04 (0.93..1.15) | 2, 1.02, 28.0 -> 28.5 |
| def_p8 -> def_p16 | 8 | 0.064 -> 0.066 | 0.99 | 1.01 | 68, 1.01 (0.86..1.14) | 3, 0.99, 33.2 -> 33.2 |
| def_p8 -> def_p32 | 8 | 0.064 -> 0.065 | 1.00 | 0.97 | 58, 0.98 (0.86..1.12) | 3, 1.00, 33.2 -> 33.6 |
| sw_p1 -> sw_p8 | 2 | 0.064 -> 0.068 | 1.04 | 1.01 | 10, 1.04 (0.89..1.28) | 2, 1.03, 27.9 -> 28.6 |
| sw_p1 -> sw_p16 | 2 | 0.064 -> 0.065 | 1.05 | 1.05 | 11, 1.01 (0.89..1.07) | 2, 1.02, 27.9 -> 28.4 |
| sw_p1 -> sw_p32 | 2 | 0.064 -> 0.067 | 1.02 | 0.99 | 12, 0.98 (0.87..1.04) | 2, 1.07, 27.9 -> 29.0 |
| sw_p8 -> sw_p16 | 8 | 0.065 -> 0.065 | 1.02 | 0.99 | 78, 1.02 (0.87..1.18) | 4, 0.99, 39.1 -> 38.3 |
| sw_p8 -> sw_p32 | 8 | 0.065 -> 0.065 | 1.01 | 0.96 | 76, 0.98 (0.87..1.11) | 4, 1.06, 39.1 -> 40.3 |

Heavy pairs are few (2 to 4 per comparison; the drop in def_p1 -> def_p16 is mailman's `eval.py`, 6.5 -> 0.2 s: same text, different state of the task): a vim macro over the CSV (21.7 s with 1 agent, 22.2 s with 27: +2.2 %; 21.7 -> 22.3 s in the switches jobs: +3.2 %), a vim substitute (6.30 -> 6.34 s), `./configure` of OCaml (4.61 s with 8, 5.06 s with 27: +10 %). Category medians of build, test, network, script and sleep move by factors of 0.05 to 4 between jobs (`tool_wait_compare.md`), but that is the mix of commands (agents at higher load do not get as far in their task), not contention; only the exact pairs and the cheap categories carry the comparison. Reading: with tasks limited to 1 CPU each and most containers idle while their agent waits for the GPU, 27 containers do not load 24 cores.

## 4. Per agent

Shares of the agent's wall time, median over agents. model = inside generate calls and compaction rebuilds (MEASURED); own GPU part = ledger `gpu_row_share_s` (its rows' part of each shared step); waiting for the shared GPU = model minus own part (DERIVED: other agents' rows in the same steps, gaps between steps). The 1-agent rows are 2 agents.

| job | agents | median wall s | tools | model | own GPU part | waiting for the shared GPU | ended by time limit | their tools / their limits | per agent p50 / max | agents above 10 % |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| def_p1 | 2 | 1800 | 51.3 % | 65.0 % | 65.0 % | 0.0 % | 1 | 924 / 1800 s (51.3 %) | 51.3 % / 51.3 % | 1 |
| def_p8 | 8 | 1674 | 13.6 % | 97.0 % | 15.2 % | 79.2 % | 3 | 651 / 3900 s (16.7 %) | 15.7 % / 25.6 % | 2 |
| def_p16 | 16 | 1800 | 2.2 % | 98.5 % | 7.3 % | 88.8 % | 11 | 443 / 17400 s (2.5 %) | 1.0 % / 15.2 % | 1 |
| def_p32 | 27 | 1800 | 0.7 % | 98.9 % | 4.3 % | 94.2 % | 20 | 582 / 31500 s (1.8 %) | 0.7 % / 13.4 % | 2 |
| sw_p1 | 2 | 824 | 47.8 % | 99.2 % | 99.2 % | 0.1 % | 0 | - | - | 0 |
| sw_p8 | 8 | 1608 | 5.7 % | 98.3 % | 15.2 % | 83.0 % | 3 | 588 / 3900 s (15.1 %) | 14.9 % / 26.1 % | 2 |
| sw_p16 | 16 | 1799 | 4.7 % | 95.5 % | 8.5 % | 88.9 % | 11 | 834 / 16800 s (5.0 %) | 0.9 % / 16.9 % | 3 |
| sw_p32 | 27 | 1799 | 1.3 % | 98.6 % | 4.0 % | 92.0 % | 20 | 1466 / 31500 s (4.7 %) | 0.8 % / 35.1 % | 4 |

Timed-out agents with more than 10 % of their limit in tools: mailman at 1 agent (51.3 %), and at higher load only large-scale-text-editing (10.8 to 26.1 %; vim macros of 6 to 22 s each, one 120 s command timeout), rstan-to-pystan (13.9 to 35.1 %; sleeps on its own sampling run, the 550 s apt call) and qemu-startup in `def_p32` (11.2 and 13.4 %; a 120 s command timeout, the 98.7 s `od`). The per-agent rows are in `<job>.tool_wait.md`.

## 5. Room for improvement

Today: the model emits 1.11 to 1.29 tool calls per turn (MEASURED, `tool_calls / turns`); 23 to 32 % of the turns that reach the container issue two or more relayed commands. They run strictly one after the other: the tool loop is a plain `for` over the calls of the turn (`src/agent/agent.cpp:3414`), each `tool->fn` (3451) blocks in the relay.

Savings in seconds (% of the job's tool wait):

| job | (a) parallel read-only calls | turns with 2+ commands / turns | (b) persistent shell | (c) async long calls | long calls followed by a read-only turn | (e) batch runtime bookkeeping | stat calls / second reads |
|---|---:|---:|---:|---:|---:|---:|---:|
| def_p1 | 0.4 (0.04) | 17 / 69 | 7.8 (0.77) | 38.1 (3.75) | 1 of 5 | 0.7 (0.07) | 23 / 2 |
| def_p8 | 2.3 (0.12) | 75 / 321 | 34.4 (1.85) | 0.0 (0.0) | 0 of 12 | 7.1 (0.38) | 96 / 9 |
| def_p16 | 5.1 (0.28) | 163 / 523 | 63.7 (3.48) | 107.3 (5.87) | 3 of 9 | 13.0 (0.71) | 204 / 19 |
| def_p32 | 5.8 (0.52) | 179 / 700 | 78.6 (7.07) | 0.0 (0.0) | 0 of 6 | 21.7 (1.96) | 237 / 31 |
| sw_p1 | 0.7 (0.18) | 23 / 71 | 7.1 (1.77) | 26.0 (6.50) | 2 of 3 | 0.1 (0.04) | 12 / 1 |
| sw_p8 | 4.0 (0.36) | 90 / 312 | 38.6 (3.51) | 0.0 (0.0) | 0 of 9 | 8.1 (0.74) | 139 / 8 |
| sw_p16 | 3.7 (0.17) | 132 / 495 | 53.0 (2.39) | 46.2 (2.08) | 2 of 17 | 10.6 (0.48) | 131 / 21 |
| sw_p32 | 5.7 (0.20) | 207 / 689 | 79.7 (2.82) | 42.4 (1.50) | 1 of 16 | 20.6 (0.73) | 224 / 31 |

**(a) Independent calls of one turn in parallel -- ARITHMETIC, 0.04 to 0.52 % of tool wait.** Rule: per turn, runs of consecutive model-issued commands that are read-only (read_file, list_files, or a `run` made only of whitelisted read commands, with no redirection to a file, no background part and no heredoc), not interrupted by any other model command; saving = sum minus max of the run. The multi-call turns are cheap reads (0.07 s each), so there is almost nothing to overlap. Official conditions: unchanged. Risk: ordering bugs for no gain. Not worth building on these logs.

**(b) A shell that stays in the container instead of one `docker compose exec` per call -- ESTIMATED upper bound, 0.8 to 7.1 % of tool wait (7 to 80 s per job; 0.065 s x calls).** It is the largest runtime-only item at 32 agents and still 3 s per agent per 1,800 s. Official conditions: the task container, image, limits and verifier are untouched, but a long-lived helper process would exist in the container (visible in `ps`, holds memory of the task's quota), and a shell that keeps state between calls (cwd, environment) changes what a command sees unless each call runs in a fresh subshell. Risks: a hung command blocks the channel; timeouts must kill a process group instead of a client. Minimal measurement: on an idle task container, 50 x `true` through `docker compose exec`, through `docker exec`, and through a pipe to a running `bash`: this splits the 0.065 s into compose start-up, exec start-up and the remainder.

**(c) Asynchronous long calls -- ARITHMETIC upper bound, 0 to 6.5 % of tool wait (0 to 107 s per job).** Rule: a call of 30 s or more (build, test, network, vm, script; last command of its turn; returned normally) whose next turn issues only read-only commands; saving at most min(call, generation time of that next turn). Only 0 to 3 long calls per job qualify, and whether that next turn needed the result cannot be read from the logs. The reason it is small: the model already runs its long jobs in the background (`( make ... > log ) &`, `nohup`, `run_background` used 1 to 6 times per job at 8 to 32 agents) and then **blocks in a fixed `sleep N`** to wait for them: 9 to 17 sleep calls per job, 251 to 1,356 s, 16 to 73 % of tool wait at 8 to 32 agents. In 1 to 6 of them per job (3 to 762 s) the awaited job had already ended when the sleep returned. A wait that returns when the background job exits (or after N s) would cut the overshoot; its size is not in the logs (the job's end is not timestamped): between 0 and the figures of the last column of the shape table. Also lost entirely: commands that hit the 120 s command timeout (1 to 2 per job, 120 to 240 s) return no output at all, e.g. `sleep 120; tail log` under the default `run_timeout_s` of 120 (`serve.cpp:370`, `agent.cpp:3855`). Official conditions: a wait tool is an agent feature; nothing of the task changes. Risk: the model has to adopt it. Minimal measurement: let `run_background` (`agent.cpp:3843-3850`) append the job's end time and exit status to its log file, rerun one fix-ocaml-gc and one rstan-to-pystan trial, and compare each sleep's end with the awaited job's end.

**(d) Harness round trip -- no polling interval; nothing to remove beyond (b).** The server side waits on a condition variable with a predicate (`serve.cpp:386`, `796`); the harness loops without sleeping (`housho_client.py:83-97`). The only sleeps in `serve.cpp` are the energy sampler (721), the ledger writer (735) and the admission loop (353): none is on the call path. The round trip is inside the 0.065 s per call and is the same with 1 and with 27 sessions, so it does not queue today. One latent limit: every live session parks one thread of asyncio's default executor in its long poll (`housho_client.py:66`, `92`); the default pool has min(32, cores + 4) = 28 threads on this host and harbor does not replace it, and `POST /result` (80) and the progress call (89-91) need a thread from the same pool. With 27 sessions it fits; with 28 or more live sessions in one harbor process the result of a finished command could wait for another session's poll to return (up to 20 s). ESTIMATED from the code, not observed in these logs (no job reached 28 sessions). Minimal measurement: a 32-session job with the per-call fixed cost of this script (p50 and p99 of the `stat` calls).

**(e) Runtime bookkeeping calls -- ARITHMETIC, 0.04 to 2.0 % of tool wait (0.1 to 22 s per job).** All `stat` calls (`agent.cpp:2472`, `2489`, `3530`) folded into one call per turn, and the second read of a file just read (`agent.cpp:2466` after `398`) dropped. Official conditions: unchanged (same commands, fewer processes). Risk: none beyond quoting of file names in one command line. No measurement needed: the calls are counted in the trace.

Ranking by what the logs support: (c') replace fixed sleeps by a wait on the background job (bounded above by the sleep seconds, lower bound 0, measurement needed) > (b) persistent shell (7 to 80 s per job) > (e) batching (0.1 to 22 s) > (a) parallel reads (0.4 to 6 s) > (d) nothing. None of them changes the 16- to 32-agent timeouts.

## Limits

- No timestamps inside `dur_s`: the fixed cost is the lower envelope of the cheapest calls, not a measurement of `docker compose exec`; the split between round trip, exec start and shell start is unknown.
- The classification reads command text; inline code inside quotes is not parsed (`bash -c '...'` counts as script), and 5 to 29 % of tool wait sits in calls with two heavy categories, attributed to the higher-ranked one.
- Contention rests on 2 to 4 heavy and 10 to 78 light exact command pairs per comparison; the 1-agent jobs have 2 tasks.
- "Own GPU part" is an accounting split of shared steps; all rows of a step are computed together.
- Savings are sums over logged durations under the stated rules; the model's behaviour would change with the tools.
