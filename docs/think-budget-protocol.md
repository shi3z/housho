# Thinking budget and action-guided reasoning: protocol

Written and committed before any run of the sweep finished. Results go into
[action-guided-reasoning.md](action-guided-reasoning.md) when they exist.

## Why

In the first development run 56 to 90 % of the generated tokens were deliberation and single deliberations kept
an agent away from its tools for 3 to 13 minutes ([failure-analysis.md](failure-analysis.md)). The question is
whether short deliberation with frequent small actions solves more than long deliberation, for the same model.

## Conditions (plan 2)

Plan 1 of this document (commit b25cf1a) made 512 tokens the ordinary budget of the adaptive runtime. No run of
it had started when it was replaced: 512 is probably too short for a coding agent, and the aim is not fewer
thinking tokens but the most problem solving per unit of compute. 512 stays as a comparison condition.

| Id | Deliberation per turn |
|---|---|
| T512, T3000, T8192, T16384 | fixed budget. At the budget the runtime appends a closing sentence inside the deliberation and the turn continues in the same context: no output is cut and no state is discarded |
| DYN | dynamic. The runtime chooses an upper bound per turn from what it observed: 1,024 after a routine success (a file written, a memory call, a command that succeeded with little output); 4,096 normally; 8,192 on the first turn and after a failed command or test (planning, cause analysis); 16,384 when the work is stuck (design decision); 32,768 when it is still stuck after escalation. The bound is not an amount to spend. Thinking is checked every 1,024 tokens without stopping the context: while it brings new content it continues, and if it is still productive at the bound the bound is raised to the next tier (up to 32,768). It is closed when two checks in a row find that it repeats earlier thinking, or one check finds almost nothing new; a single repetitive stretch (restating a constraint, quoting code) does not close it |
| AIR | adaptive intelligence runtime: DYN, and when the work stops moving the runtime escalates one step per turn: pointer to the experience archive (if attached), design tier, thought fork into 2 to 16 distinct branches (as batch slots and attention memory allow, pruned and restarted by the branches' own checks), hard-problem tier; it continues in the adopted branch's state and returns to ordinary turns on any progress |
| AIRI | control for AIR: branches start from scratch and nothing is inherited |

"New content" is measured as the share of 8-token sequences in the last stretch that did not occur in any earlier
thinking of the agent (below 0.35: repetitive; below 0.10: almost nothing new; 0.6 or more at the bound: raise).
It is a proxy for new hypotheses, not a measurement of them; its effect is what the comparison tests.

T3000 is the baseline (what every earlier run used). Other conditions that exist in the code (T256, T1024, RA,
AG512, AIR512) are not part of this plan.

## Task sets (benchmarks/experience/training_set.json, split fixed on 2026-12-20)

* **pilot** (8 Terminal-Bench 2.0 tasks): tuning only. Never reported as an evaluation.
* **ladder** (32): the development evaluation. Not used for tuning.
* **train** (47): experience memory only. Never evaluated.
* Terminal-Bench 4.1 tasks are used for neither.

## Stage 1: pilot

Every condition runs all 8 pilot tasks, 8 at a time, each task with its own official time limit, no token
budget, same engine configuration, 65,536 positions per context (`scripts/think_sweep.sh`).
Order: T3000, DYN, T512, AIR, T8192, T16384, AIRI.

Stopping rules:

1. A run in progress is never cut; a condition is judged only on a finished run of all 8 tasks.
2. T16384 is not run if T8192 solved fewer tasks than both T3000 and T512.
3. Everything else always runs. AIR and AIRI run here as functional checks without an experience store.
4. Skips are decided by `scripts/think_sweep_gate.py` and logged in `sweep_decisions_pilot.txt`.

## Plan 3: what "productive thinking" means, and an ablation of thinking control

Added on 2026-12-20 after plan 2 was registered and before any of its runs had started.

**Binary (changed on 2026-12-20, before any run of plans 2 and 3).** Plan 2 was registered with `build-native2`
(commit 3402618) and plan 3 with a later build. Both were replaced before any of their runs started, because the
memory-pressure test found defects in the engine's page management and in the scheduler's handling of a full
pool (`docs/vcm-memory-pressure-p0.md`). All conditions of plans 2 and 3, and the pilot baseline, run on one
binary, `build-p0`, built from the commit that contains the fix; the `_b3` suffix is not used. Model, tasks,
budgets, conditions, their order, the stopping rules and the scoring are unchanged. Each job records its binary
in `binary.txt`. The development comparison A/B/C ran on an earlier binary and is not pooled with these runs.

**Binary, second change (2026-12-20, after two runs).** Two runs were made on `build-p0`: the pilot baseline
(`dev_ladder/pilot_D_1`, 4 of 8 solved) and the first condition of plan 2 (`dev_ladder/pilot_think_DYN`, 2 of 8).
They showed that the cost of a trial stopped by the time limit, 13 of these 16 trials, was not recorded per task. The
server now keeps a ledger (`docs/token-ledger.md`); that is a new binary, `build-ledger` (commit `3aaba84`), and the
registered runs start again on it from the pilot baseline, in a directory of their own,
`results/official_benchmarks/dev_ladder_ledger/`. Model, tasks, budgets, conditions, their order, the stopping rules
and the scoring are unchanged; the ledger adds counters and nothing reads them to decide anything (the same greedy
prompts give the same text on both binaries, `results/ledger/build_ledger/same_output.txt`). The two `build-p0` runs
are kept as they are, with per-task costs recovered from the server's session files
(`recovered_costs.csv`). They are a second sample of the same conditions on another binary: they are reported
beside the `build-ledger` runs, labelled, and are not added to them.

The 8-token novelty of DYN is not productivity: reasoning that restates what it needs can score low, and new
wording of an old idea scores high. The probe condition measures the reasoning instead of its wording.

**Productivity probe.** At a check the generation is paused; the paused context is forked (shared attention
pages, a copy of the recurrent state) and the fork is asked, inside the deliberation, for four lines:
new idea since the last check (yes/no), open questions left (a number), next action ready (yes/no), going back
to an idea already rejected (yes/no). The fork is released; the agent's own context never contains the question.
Rules:

| Signal | Effect |
|---|---|
| new idea, or fewer open questions than at the last check | continue; at the bound, raise it to the next tier |
| no new idea and an action ready | close and act |
| going back to a rejected idea without a new one | close |
| no new idea and open questions not falling, on two checks | close (on one check if the n-gram measure also says repetition twice) |
| low n-gram novelty alone | never closes (counted as `probe_kept`) |
| unreadable answer | never closes; the tier bound still applies |

Outside a turn the runtime already tracks whether thinking led anywhere: file changes and changed test outcomes
reset the stall counter that selects the tier and drives escalation. Probe tokens count against every budget and
are reported separately, never as useful generation. The probe is the model's own report; whether it is a better
signal than n-grams is what the comparison tests, on solved tasks, not on the probe's opinion.

**What is recorded about the probe** (`scripts/probe_report.py`, per task): probes made, unreadable answers,
checks that continued / raised the bound / closed (by reason), checks the n-gram measure alone would have closed;
generated and prompt tokens of the probes and their share of the task's generated tokens; time of the probe's
generation and of the state copy (fork and release) and their share of wall time and of model time; and the
task's outcome beside these, with a correlation that is descriptive only at 8 tasks.

**Not run now, kept as options for later** (`think_probe_interval`, `think_probe_on_stall`): a probe at most
every 2,048 / 4,096 / 8,192 thinking tokens, and an event-driven probe made only at a check where the n-gram
measure reports repetition. They are compared only after the results of the registered runs are in.

**Ablation** (pilot tasks first, same rules as stage 1):

| Id | Thinking control |
|---|---|
| TM | none: the model alone ends its thinking (turn limit 40,000 tokens) |
| T3000 (and T512, T8192, T16384) | fixed budget |
| DYNT | tiers only: bound by situation, closed at the bound, no repetition check, no raising |
| DYN | tiers + n-gram repetition check + raising (plan 2) |
| DYNP | tiers + productivity probe |
| AIR / AIRP | adaptive intelligence runtime on DYN / on DYNP |

DYNT, DYNP and AIRP keep 12,288 positions of the context free for the answer and its tool call whatever the
thinking bound is (`think_answer_reserve`); with 65,536 positions per context and a context budget of at most
24,000, the 32,768 tier fits. DYN and AIR of plan 2 have no such reserve: a turn that used the whole 32,768 tier
near a full context could end without an answer; such turns are counted (`cutoffs`).

Budgets: every comparison is made twice, at equal wall time and at equal generated tokens per task. The token
total of a task is the session's: the lead, every thought-fork branch (adopted or not) and probes.

**Scaling curve.** `scripts/scaling_curve.py` draws, per condition, the share of tasks solved within a given
number of generated tokens and within a given wall time.

## Stage 2: development evaluation (32 tasks)

Promoted from the pilot: T3000 always; the two other conditions with the most pilot tasks solved (ties: fewer
generated tokens per solved task, then shorter mean time). AIR and AIRI are added to stage 2 if their pilot runs complete without runtime errors. Each promoted condition runs twice, independently:

* **equal time**: one wall-time budget per task for all conditions;
* **equal tokens**: one generated-token budget per task for all conditions (branches' tokens count).

The two budgets are chosen from the baseline's pilot run so that it solves 20 to 60 % of the pilot tasks
(`scripts/pilot_budget_report.py`); they are fixed before stage 2 starts.

## What is recorded

Solved tasks; time to the first file change and to the first own check; share of tokens in deliberation;
commands per 1,000 generated tokens; generated tokens and GPU time per solved task. Behaviour comes from the
agent's own command trace (`scripts/failure_analysis.py`), never from the grading tests. Grading results are
read only after a run, by the report scripts; they are not given to an agent, a branch judge or the experience
store.

## Thermal throttling

The GPU reaches its limit (84 °C) in every long run and the clock falls from 1,410 to about 1,100 to 1,270 MHz.
Limits are not changed. Every job records mean temperature and clock while busy
(`telemetry_summary.json`); conditions run back to back from a hot GPU, so all of them are throttled. Solved
counts under a token budget do not depend on the clock; under a time budget they do, so the clock is reported
beside every equal-time comparison and a difference in mean clock of more than 5 % between two conditions is
flagged.

## Two different savings, measured separately

* **Compaction rebuilds avoided** (longer context, low-water rebuild, reusable prefix): prompt tokens evaluated
  again after a compaction, `again: compaction rebuild` in `prefill_by_kind`, and the seconds spent in rebuilds.
* **State restored instead of recomputed** (virtual context memory): sequences evicted and restored, pages and
  bytes moved over PCIe, positions restored from host memory. A restore replaces a prompt evaluation only where
  the context would otherwise have been dropped; in a run where the GPU pool was never short nothing is restored
  and the host tier has no effect to report.

`scripts/compare_dev_conditions.py` lists both groups in separate rows; neither is credited with the other's effect.

## Note on reading single runs (added after the pilot was repeated on `build-ledger`)

The unchanged baseline solved 4 of 8 on `build-p0` and 1 of 8 on `build-ledger`, with greedy decoding and command
histories that part within the first few commands ([token-ledger.md](token-ledger.md)). The registered conditions
and their order are unchanged. Two further runs of the baseline on `build-ledger` are appended after the queue to
measure the spread between runs of one condition; differences between conditions smaller than that spread will be
reported as not distinguishable.

## Fixed short budgets around T512 (registered 2026-12-23, before any of these runs)

Reason: T512 solved 4 and 5 of 8 in its two equal-time runs and 4 of 8 in the 20,000-token arm,
against 1 to 3 for the baseline D (= T3000) over three runs. Whether this is a property of a
short fixed budget or one draw is tested by repetition and by its neighbours.

Conditions: T128, T256, T512, T1024, T2048 and the baseline D (T3000). Same eight pilot tasks,
same binary (`build-ledger`), same harness, official verifier for scoring only.

Step 1, equal generated tokens: every task stops at 20,000 generated tokens and is scored at
that point. Two runs per condition (`_tok20k`, `_tok20k_r2`); the existing `_tok20k` runs of
T512 and T3000 are run 1 of those two conditions.

Step 2, equal time: only conditions whose two token-arm runs both solve at least as many tasks
as the better of the two baseline runs go on; each gets two equal-time runs beside the existing
ones. If none qualifies, step 2 consists of one more T512 and one more D run.

Reported per condition and task: solved (per run and of all runs), generated tokens, re-prefill
share, own checks, tool calls, time until the task ended, thermally limited share of the run.
Derived: solved per GPU-hour, per million generated tokens, per kWh (from the 1 Hz power log).
No ranking is stated from fewer than two runs per condition; missing values stay missing.

### Dynamic budget starting from T512 (registered 2026-12-23, before its runs)

No new mechanism: the existing action-guided mode AG512 (`think_action`) is the candidate.
Ordinary turns have 512 tokens of deliberation, exactly as T512; 4,096 only on the first turn
(planning) and when there is a concrete sign that the work is stuck: no file change and no new
test outcome for three turns, or two failed test runs in a row. Known difference besides the
budget: the sentence with which the runtime closes a deliberation differs between AG512 and
T512; a difference in results cannot be attributed to the budget rule alone.

Test: AG512 beside T512 in the 20,000-token arm, two runs each (the same runs as above for
T512). It goes on to the equal-time step under the same rule as the fixed budgets. Recorded in
addition: turns that received the long budget, and thinking tokens per turn.

## Re-prefill: a long budget with a small rebuild (registered 2026-12-23, before any run)

Finding from the saved runs (`scripts/reprefill_breakdown.py`, ledger counters of the lead agents): in the 20,000-token
arm 48-57 % of all prompt tokens are evaluated again, and all of them at compactions at the context limit (budget
12,000, at most 24,000). Positional pages evicted and restored: 0. Forks: 0. Thinking stripped: 0. Tool results are new
tokens, nothing is rebuilt after a tool call. The common prefix of the context before and after a compaction is the
system prompt, 2,152 tokens in every session, and it is reused every time (a snapshot at its end); after it the rebuilt
text differs from the first token on, so no further positional rows or recurrent state can be reused: both depend on
every token before them. Per compaction 2,800-8,800 tokens are evaluated (mean about 5,000) and a compaction comes
every 3,600-5,300 generated tokens. The earlier long-budget run (60,000, rebuild to half) still re-evaluated 40 %:
its rebuilds were 30,000 tokens each.

Hypothesis: what matters is the distance between compactions relative to the size of a rebuild. A budget of 48,000
with a rebuild to a quarter (12,000) and the stable prefix leaves room for 36,000 new tokens; a session of the
20,000-token arm produces about 35,000 (generated plus tool results), so most sessions would compact once or not at all.

Test, with the evaluation binary unchanged (session options only): condition T512 with
`context_budget 48000, context_budget_max 48000, compact_target 0.25, stable_prefix true`, tag `_tok20k_rp48`, two runs,
beside the two T512 runs of the 20,000-token arm. The 8 pilot tasks are tuning tasks. Reported: re-prefill share,
compactions, tokens evaluated per compaction, total tok/s, solved per GPU-hour and per kWh, step time (longer contexts
make a step slower), thermal state. Expected if the hypothesis holds: re-prefill share under 20 %. It is not adopted on
the share alone: solved tasks per GPU-hour must not be lower than T512's in both runs. No change to the agent or the
engine is made for this test; a rebuild size in tokens (instead of a share of the budget) is the next step only if the
test supports the hypothesis.

## Validation of the short budgets on unused tasks (rule registered 2026-12-23, before the second runs)

First runs of the 20,000-token arm (one run each, 8 pilot tasks, tuning data): T128 4, T256 3, T512 4, T1024 1,
T2048 1, T3000 1 solved. One run each decides nothing.

"Reproduced" is defined now: over the two runs of a condition (16 task-runs), T128 and T512 each have at least 3 more
solved task-runs than each of T1024, T2048 and T3000. If only one of the two short budgets meets this, it alone goes on.

If reproduced: the short budgets that met the rule and the baseline T3000 run on tasks that no run has used so far,
`ladder:0-16` (the first 16 of the 32 ladder tasks of `benchmarks/experience/training_set.json`; that part was set
aside on 2026-12-20 for the evaluation of runtime conditions and was not used to choose any budget), same options as
the 20,000-token arm, 8 tasks at a time, official verifier unchanged. One run of each condition first (paired by task),
then a second run of each. Nothing is tuned on these tasks: no condition is added, changed or dropped after looking at
them, and a result there is reported as it is. The remaining 16 ladder tasks stay unused.

T32 and T64: considered only if both T128 and T512 met the rule, and then on the pilot tasks (tuning), not on the
ladder tasks.

Reported per condition and run (`scripts/short_budget_table.py`): solved per GPU-hour, per million generated tokens and
per kWh, solved per task, session time of the solved tasks, thinking tokens, tool calls, check commands (a pattern
count over the agent's own shell commands), prompt tokens evaluated again, share of the run under thermal limit. A
reward the harness did not record is "missing", neither solved nor failed. Note for reading the arm: several sessions
end at the task's official time limit before they have generated 20,000 tokens, so the arm is not purely equal-token.

### Deviation during the second sweep (2026-12-23)

Between about 16:30 and 17:05 a CPU-only job unrelated to the sweep (the reference check of another model's port)
ran on the same machine and, in at least five runs, held about 47 GB of anonymous memory for up to two and a half
minutes beside the 62 GB model mapping (125 GB RAM). The GPU was not used by it. The runs `T1024_tok20k_r2`
(16:26 to 17:00) and possibly the start of `T3000_tok20k_r2` overlap it. Whether it slowed them is not known; their
throughput is to be compared with the first runs before they are used, and the overlap is reported with them.

### Result of the two runs (2026-12-23): the short-budget advantage is not reproduced

Solved task-runs of 16 (two runs of the eight pilot tasks, 20,000 generated tokens per task):

| Condition | Run 1 | Run 2 | Total | Solved per GPU-hour, run 1 / run 2 |
|---|---|---|---|---|
| T128 | 4 | 1 | 5 | 6.47 / 1.28 |
| T256 | 3 | 2 | 5 | 5.00 / 3.74 |
| T512 | 4 | 2 | 6 | 6.07 / 3.82 |
| T1024 | 1 | 4 | 5 | 1.74 / 7.25 |
| T2048 | 1 | 1 | 2 | 1.85 / 1.88 |
| T3000 | 1 | 1 | 2 | 2.15 / 2.00 |
| AG512 | 4 | 1 | 5 | 8.08 / 2.29 |

The registered rule asked for T128 and T512 each to have at least three more solved task-runs than each of T1024,
T2048 and T3000. Against T2048 and T3000 both have (5 and 6 against 2), against T1024 neither has (5 and 6 against
5). **The rule is not met**: no condition goes on to the unused tasks and T32 / T64 are not examined. The same
condition differs by up to three solved tasks between its two runs (T128, T1024, AG512), which is as large as the
differences between conditions. Not registered beforehand, so an observation only: the budgets up to 1,024 solved
21 of 64 task-runs, the budgets of 2,048 and 3,000 solved 4 of 32. `T1024` run 2 overlaps the host-memory
disturbance described above; its throughput (65.5 tok/s) is within the range of the other runs (46.6 to 87.2).
Full table: `docs/figures/short_budget_runs12.txt`.
