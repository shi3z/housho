# Server-side ledger: what every task cost, whatever happens to the agent or the harness

## Why

Until `build-p0` the cost of a trial reached the result tables through the harness: the Harbor adapter wrote the
agent's counters to `agent/housho_session.json` after the agent had ended. An agent stopped by the task's time limit
never got there. In the pilot baseline that was 6 of 8 trials, and the report counted their tokens as 0
("solved within 5,000 tokens: 2 of 8" was wrong). A measurement that only exists when the run ends well is not a
measurement of the runs that matter most here.

From `build-ledger` on, the inference server counts. The harness only labels the session (`task_id`, `trial_id`,
`condition`; none of them reaches the prompt or any agent option).

## What is counted, and where

Two layers, because they know different things.

**The scheduler** sees every token of the process. Each context belongs to an account
(`housho::Account`, `include/housho/scheduler.h`); the scheduler thread is the only writer.

| Counter | Meaning |
|---|---|
| `generated_tokens`, `prefill_tokens` | tokens sampled, prompt tokens evaluated: exact |
| `snapshot_cached_tokens`, `fork_inherited_tokens`, `forks` | prompt served by a parked prefix; history received by fork (neither is evaluated) |
| `steps`, `rows` | forward passes the account had rows in, and its rows |
| `gpu_step_s` | duration of those passes, each once and in full. **Measured.** Accounts that share a pass each count all of it, so this does not add up over accounts |
| `gpu_row_share_s` | each pass divided among its accounts by rows. **An attribution rule, not a measurement**; over all accounts it adds up to the busy time |
| `kv_evictions`, `kv_restores`, `kv_pages_to_host`, `kv_pages_to_gpu` (and bytes) | host tier: times the account's sequences left the GPU and came back, positional pages copied for them |
| `state_evictions`, `state_reloads` (and bytes) | the same for the recurrent state (one fixed-size state per sequence) |
| `mem_waits`, `mem_defers` | times one of its contexts was set aside, or its prompt held back, for lack of KV room |
| `first_step_unix_ms`, `last_step_unix_ms` | wall clock of its first and last pass |

Accounts per agent of a session: `conversation` (its own context and the forks it keeps), `probe` (the forks that
answer a thinking-productivity probe) and `fork_plan` (the fork that names a thought fork's lines of attack). A fork
starts in its parent's account; a branch moves its start context to its own account when it starts, and the agent
that adopts a branch's context takes it into its own from then on. A session account collects `gpu_step_s` for the
whole session, each pass once however many of its agents were in it.

**The agent** knows what its tokens were. Its counters are copied to the ledger entry when a turn's generation has
been counted, before the turn's tool calls run.

| Class | How it is counted |
|---|---|
| thinking | tokens inside the thinking block: exact. `thinking_in_discarded_turns` is the part that lies in turns later discarded whole |
| answer | prose outside the thinking block in turns that were kept: the turn's tokens minus its tool calls (by characters) minus its thinking |
| tool call | the tool calls of kept turns, a turn's tokens divided by characters |
| discarded | turns cut off by the output limit, stopped by a budget, dropped at a thought fork, cancelled; calls refused as repeats |
| probe, fork plan | from the scheduler accounts: exact |
| prefill: initial | system prompt and task |
| prefill: new information | tool output; results of memory and experience lookups |
| prefill: recomputed | rebuild after a compaction; a turn's answer evaluated again after its thinking was dropped; what a thought fork made branches evaluate again |
| prefill: not evaluated | served by a snapshot, reused at a compaction, inherited by fork |

`unclassified` is the scheduler's exact total minus the classes: the turn in progress when the record was written,
forced closing tokens, and rounding. It is reported, never spread over the classes. Per agent (`branches[]`) the
record has the three scheduler accounts and the agent's own counters; an agent that has not published counters has
`"counters": null`.

A thought fork's whole cost is the sum over its branch entries plus the fork plans (`thought_fork`), adopted or not.
Probe cost is `probe` (contexts, generated, prefill, row share of GPU time).

## Persistence

* `<data>/ledger/<session>.json`: the session's record, replaced atomically (write to a temporary file, rename)
  every `--ledger-period` seconds (default 2) while the session is queued or running.
* Once more, with `fsync`, when the session ends, in whatever way: done, budget, cancelled by the harness at the
  time limit, error. `"final": true`.
* On `SIGTERM` or `SIGINT` the server writes the record of every unfinished session
  (`"server_end": "server received signal 15"`, `"final": false`) and then lets the signal take its default course.
* `SIGKILL`, a crash, power loss: nothing can be written at that moment. The last periodic record stays, at most
  one period old (`"final": false`, `"server_end": null`, `written_unix_ms` says how old).
* `<data>/ledger/<session>.turns.jsonl`: one line per finished turn (time, agent, generated, thinking, prompt,
  cached, why it stopped), appended when it happens.
* `GET /v1/ledger`, `GET /v1/ledger?task_id=...`, `GET /v1/ledger/<session>`: the last records, also of sessions
  the harness has deleted.
* `harness_last_poll_unix_ms` shows a harness that went away without ending its session. Such a session is not
  stopped by the server (that would be a change of behaviour); it shows in the record as running without a poll.

**Unknown is null.** A session that never started has `null` for every counter group. In `trials.csv` an unknown
cell is empty; `summary.json` gives every ledger sum together with `trials_counted` and `trials_unknown`.
`scripts/pilot_budget_report.py` and `scripts/scaling_curve.py` leave a trial without a record out of the
"solved within N tokens" counts (it stays in the denominator) and say so.

## What it does not change

Accounts and ledger entries are written by the code paths that already existed and read by nothing that decides
anything: no admission, scheduling, sampling or agent decision looks at them. The prompts are unchanged.

## Verification (`build-ledger`, commit `3aaba84`)

Raw output: `results/ledger/build_ledger/`. `tests/ledger_test.py` runs sessions in throw-away containers against a
server it starts itself, in three phases; all 36 checks passed (`ledger_test.txt`, `phase_{a,b,c}.json`).

| Check | Result |
|---|---|
| Generated tokens, sum over sessions against the scheduler's total | 12,550 = 12,550 (phase A), 18,647 = 18,647 (under memory pressure) |
| Prefill tokens, sum over sessions against the scheduler's total | 8,817 = 8,817 |
| GPU row shares against the busy time | 299.73 s = 299.73 s |
| Each agent's own turn-by-turn count against the scheduler's count for its accounts | equal in all four sessions (441, 1,410, 3,864, 6,835) |
| Per-turn lines against the agent's count | 441 = 441 |
| Session stopped by the harness at its deadline (`DELETE`) | final record, status `cancelled`, 1,410 generated and 238 prefill tokens |
| Thought fork with two branches | both branches in the record: 3,073 generated, 1,037 prefill, 4,908 inherited without prefill; fork plan 120 generated |
| Thinking probes | 6 probe contexts = 6 probes counted by the agent; 40 generated, 450 prefill, 34,986 inherited |
| Harness that stops polling without ending its session, then `SIGTERM` to the server | record written at the signal, `final: false`, `server_end` set; the server still ends by `SIGTERM` (exit -15) |
| `SIGKILL` to the server with two sessions running | both files parse, `final: false`, 0.43 s old at the kill, token counts not below those read 1 s earlier |
| KV pool of 0.25 GiB for six sessions, host tier and page-bookkeeping check on | all six ran to the harness deadline, none with an error; 28 evictions and 24 restores counted in the sessions (engine: 29 and 24; the difference is a sequence no session owns, a parked snapshot); 330 of 331 pages copied to the host attributed |

That last phase is also the first time evictions happened under the agent runtime rather than in a scheduler test:
no illegal access, no failed decode, no bookkeeping violation in the server log.

**Nothing computed has changed.** `tests/same_output_check.py`: five prompts, greedy, one at a time, on `build-p0`
and `build-ledger`: identical text and token counts for all five (`same_output.txt`). This covers one sequence at a
time; with several sessions in a batch the text depends on batch composition on any binary, so it cannot be compared
that way.

The memory-pressure fix was checked again on this binary, since the counters touch the scheduler and the KV manager:

| Test | Result on `build-ledger` |
|---|---|
| `native_kv_partial_restore` (the deterministic reproduction of the illegal access) | passed |
| `native_kv_stress`, 3,000 operations with the host tier, logits against a never-evicting engine | 0 mismatches (331 evictions, 257 restores) |
| `native_kv_stress`, 3,000 operations without the host tier | 0 mismatches |
| `compute-sanitizer --tool memcheck`, 250 operations | `ERROR SUMMARY: 0 errors` |
| `test_kv_pressure` without the host tier | exit 0: jobs finish or end with an explicit error, none hangs |
| `test_kv_pressure` with the host tier and bookkeeping check | exit 0, 34 checks passed, `mem_waits 0` |
| `native_kv_tier_check` at 65,536 positions | logits identical; restore 102.2 ms (102.3 ms before the fix, 103.1 ms on `build-p0`); first eviction 358.9 ms |
| `test_correctness_native` | exit 0 |
| `test_agent_native` | exit 0, 34 passed, 0 failed |

## What is not established

* The ledger has been checked against the scheduler's totals in one run of an hour with eight tasks (below) and in
  runs of minutes. Runs with thought forks, probes or evictions at that length have not been checked yet.
* `answer` and `tool call` are a division of a turn's tokens by characters, not token counts. The division can
  give them slightly more than the turn's tokens that were not thinking (the thinking count is exact, its share by
  characters is not), so `unclassified` can be a small negative number: at most 114 tokens of 25,156 in one session
  of the pilot, 242 of 210,271 over the run. Totals and thinking are not affected. Not corrected, because it would
  change the binary during the registered comparison.
* `gpu_row_share_s` is an attribution. No measured GPU time per session exists other than `gpu_step_s`, which
  overlaps between sessions.
* A session abandoned by its harness keeps running and keeps using the GPU until its own limits end it. The record
  shows it; nothing stops it.
* If the server is killed, the tokens of the last period (2 s) and the classes of the turn in progress are lost.
* Per-slot tier counters can miss a transfer that happens in the instant a sequence is moved to another slot
  (defragmentation). Not observed; the test's sums differ from the engine's totals only by the snapshot's share.

## Runs made before the ledger

`pilot_D_1` and `pilot_think_DYN` ran on `build-p0`. The server of that binary already wrote each session's result
when the session ended, including sessions the harness cancelled at the time limit, but without naming the trial.
`scripts/recover_session_costs.py` pairs sessions with trials by the length of the run (and, where several ran
equally long, by order, which the output marks). For `pilot_D_1` the pairing is confirmed three ways: the two trials
the harness did report have exactly the tokens of their sessions (41,005 and 21,604), the first commands of the
others name their task's files, and the sum over sessions is the server's total (215,343). For `pilot_think_DYN`
four trials ran equally long and are paired by order only.

| Pilot baseline, `build-p0` | Reward | Ended | Agent time (s) | Generated | of which thinking | Turns |
|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 0 | time limit | 1,802 | 24,662 | 20,685 | 25 |
| dna-assembly | 0 | time limit | 1,800 | 24,699 | 19,655 | 25 |
| fix-ocaml-gc | 1 | done | 3,245 | 41,005 | 32,386 | 104 |
| install-windows-3.11 | 0 | time limit | 3,600 | 59,011 | 42,612 | 76 |
| large-scale-text-editing | 1 | time limit | 1,200 | 14,733 | 12,470 | 14 |
| mailman | 1 | done | 1,639 | 21,604 | 16,317 | 41 |
| qemu-startup | 0 | time limit | 900 | 11,330 | 7,942 | 14 |
| rstan-to-pystan | 1 | time limit | 1,800 | 18,299 | 11,194 | 41 |

![Tokens per task of the pilot baseline](figures/pilot_D_1_tokens.png)

76 % of the generated tokens of this run were thinking (163,261 of 215,343). The earlier report's token-budget
table for this run was wrong; with these counts the four solved tasks ended within 14,733, 18,299, 21,604 and
41,005 generated tokens.

Reproduce: `python3 tests/ledger_test.py build-ledger/housho-serve <model.gguf> <out dir>`;
`python3 tests/same_output_check.py build-p0/housho-serve build-ledger/housho-serve <model.gguf>`;
`python3 scripts/recover_session_costs.py <job dir>`; `python3 scripts/plot_ledger.py <prefix> <job dir>`.

## First hour-long run on the ledger: pilot baseline on `build-ledger`

`results/dev_comparison/ledger_pilot_D_1/` (condition D, the same eight tasks, official limits, 3,613 s). Every
session has a final record, including the seven the harness cancelled at the time limit; no value is unknown. The
sessions' sums equal the scheduler's totals: 210,271 generated and 350,388 prompt tokens.

| Task | Reward | Ended | Wall (s) | Generated | Thinking | Discarded | Prompt evaluated | of which new tool output | of which again after compaction |
|---|---|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 0 | time limit | 1,800 | 25,210 | 21,925 | 2,655 | 59,019 | 21,195 | 34,884 |
| dna-assembly | 0 | time limit | 1,800 | 25,156 | 18,488 | 3,172 | 14,260 | 5,427 | 8,006 |
| fix-ocaml-gc | 1 | done | 2,080 | 25,765 | 20,793 | 0 | 83,964 | 48,623 | 32,901 |
| install-windows-3.11 | 0 | time limit | 3,600 | 58,605 | 40,851 | 318 | 85,904 | 19,130 | 64,491 |
| large-scale-text-editing | 0 | time limit | 1,200 | 15,381 | 12,521 | 901 | 11,084 | 2,417 | 8,064 |
| mailman | 0 | time limit | 1,800 | 25,284 | 22,209 | 1,548 | 42,631 | 15,354 | 26,732 |
| qemu-startup | 0 | time limit | 900 | 11,744 | 8,248 | 1,708 | 14,387 | 4,979 | 9,104 |
| rstan-to-pystan | 0 | time limit | 1,800 | 23,126 | 15,183 | 0 | 39,139 | 13,811 | 23,706 |

![Tokens per task, pilot baseline on build-ledger](figures/ledger_pilot_D_1_tokens.png)

* 76 % of the generated tokens were thinking (160,218 of 210,271). 10,303 tokens (4.9 %) were discarded, nearly all
  of them the turn in progress when the time limit cancelled the session.
* 59 % of the prompt tokens evaluated were evaluated again after a compaction (207,888 of 350,388); 37 % were new
  tool output.
* No eviction, `mem_waits 0`, `mem_defers 0`, peak process VRAM 77.6 GiB. The GPU was thermally limited for 51 % of
  the samples (81.8 C mean while busy, 85 C maximum).

### The same condition solved four of eight on `build-p0` and one of eight here

Both runs are condition D on the same tasks with the same limits; agents decode greedily. The command histories
still part within the first two to five commands in seven of the eight tasks
(`results/dev_comparison/ledger_pilot_D_1/divergence_vs_build_p0.md`, `scripts/compare_runs_divergence.py`):

| Task | Identical leading commands | `build-p0` | `build-ledger` |
|---|---|---|---|
| custom-memory-heap-crash | 4 | 0 | 0 |
| dna-assembly | 2 | 0 | 0 |
| fix-ocaml-gc | 76 | 1 | 1 |
| install-windows-3.11 | 2 | 0 | 0 |
| large-scale-text-editing | 5 | 1 | 0 |
| mailman | 4 | 1 | 0 |
| qemu-startup | 2 | 0 | 0 |
| rstan-to-pystan | 4 | 1 | 0 |

What this does and does not show:

* Throughput is not the difference: the three tasks that were solved before and not now generated as many or more
  tokens in the same time (15,381 against 14,733; 25,284 against 21,604; 23,126 against 18,299).
* A single sequence decoded alone gives identical text on both binaries (`same_output.txt`). The runs differ
  anyway, so something that varies between runs (which sequences share a pass, the timing and content of command
  output) is enough to change a greedy agent's next command early on. Which of these it is has not been isolated.
* One run per binary cannot tell a change caused by the binary from the variation between runs of one binary.
  The baseline is therefore repeated twice on `build-ledger` after the registered queue (`pilot_D_2`,
  `pilot_D_3`; same condition, nothing changed). Until then: **a difference of three solved tasks out of eight
  between two single runs is not evidence for or against any condition**, and the sweep's single runs have to be
  read with that in mind.
* The 20 to 60 % band the pilot was meant to find holds for one of the two runs (50 %) and not the other (12.5 %).
