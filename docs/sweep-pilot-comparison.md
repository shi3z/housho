# Pilot sweep on `build-ledger`: conditions side by side

Status: 2026-12-21 06:30 JST. Tuning data on the eight pilot tasks (Terminal-Bench development tasks, official
limits and verifier, eight tasks concurrently on one A100). One run per condition so far. All runs on one binary
(`build-ledger`, SHA-256 `5530d7e5…0651`); the two earlier runs on `build-p0` are not pooled with these.
Numbers come from the server-side ledger ([token-ledger.md](token-ledger.md)); no value in these runs is unknown.
Regenerate with `scripts/compare_conditions.py`. Raw data: `docs/figures/sweep_pilot_conditions.csv`,
`docs/figures/sweep_pilot_tasks.csv`, `results/dev_comparison/sweep_pilot_ledger/`.

**What can be concluded: nothing about which condition is better.** The unchanged baseline alone solved 4 of 8 in
one run and 1 of 8 in another. Every difference in the table below is within that.

![Conditions side by side](figures/sweep_pilot.png)

| Run | Solved | Timeouts | Ended by itself | Generated, all branches and probes | per solved task | Solved per GPU-hour | Thinking share | Prompt evaluated again | share of prompt | Forks | finished | Branches | State adopted | Busy tok/s | Thermal-limited share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D (pilot_D_1) | 1/8 | 7 | 1 | 210,271 | 210,271 | 1.0 | 0.762 | 207,888 | 0.593 | 0 | 0 | 0 | 0 | 66.33 | 0.511 |
| T512 (pilot_think_T512) | 4/8 | 6 | 2 | 189,310 | 47,328 | 4.0 | 0.581 | 247,774 | 0.559 | 0 | 0 | 0 | 0 | 63.2 | 0.63 |
| DYN (pilot_think_DYN) | 3/8 | 7 | 1 | 204,730 | 68,243 | 3.0 | 0.775 | 179,916 | 0.537 | 0 | 0 | 0 | 0 | 66.81 | 0.524 |
| T8192 (pilot_think_T8192) | 2/8 | 7 | 1 | 206,378 | 103,189 | 2.0 | 0.796 | 190,246 | 0.547 | 0 | 0 | 0 | 0 | 72.5 | 0.509 |
| T16384 (pilot_think_T16384) | 4/8 | 7 | 1 | 213,119 | 53,280 | 4.0 | 0.783 | 208,914 | 0.533 | 0 | 0 | 0 | 0 | 67.29 | 0.54 |
| AIR (pilot_think_AIR) | 1/8 | 8 | 0 | 365,445 | 365,445 | 1.0 | 0.755 | 375,639 | 0.53 | 7 | 2 | 71 | 0 | 122.12 | 0.907 |
| AIRI (pilot_think_AIRI) | 1/8 | 7 | 1 | 319,197 | 319,197 | 1.0 | 0.699 | 356,528 | 0.357 | 5 | 3 | 71 | 0 | 116.54 | 0.944 |

| Task | D | T512 | DYN | T8192 | T16384 | AIR | AIRI | Solved in |
|---|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 0 t | 1 | 1 t | 0 t | 1 t | 0 t | 0 t | 3 of 7 |
| dna-assembly | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| fix-ocaml-gc | 1 | 1 | 1 | 1 | 1 | 1 t | 0 t | 6 of 7 |
| install-windows-3.11 | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| large-scale-text-editing | 0 t | 1 t | 1 t | 0 t | 1 t | 0 t | 1 | 4 of 7 |
| mailman | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| qemu-startup | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| rstan-to-pystan | 0 t | 1 t | 0 t | 1 t | 1 t | 0 t | 0 t | 3 of 7 |

`t`: the harness stopped the agent at the task's time limit (the workspace is scored as it was).

Definitions. *Generated*: every token the scheduler decoded for the task's session, including branches that were
not adopted, fork plans and probes. *Solved per GPU-hour*: solved tasks divided by the agents' wall time (first session
start to last session end; the official verifier, which runs afterwards without the GPU, is excluded), during
which the GPU served only this run (measured; not an apportioning between sessions). *Prompt evaluated again*:
prompt tokens evaluated after a compaction, a thinking strip or a fork, as the agents classified them. *Ended by
itself*: the agent declared the task done before the harness's time limit. *Forks finished*: forks whose branches
had all ended before the session ended. *State adopted*: forks after which the lead went on in a branch's own
context.

## Same task, same seed

Agents decode greedily and their sampler seed is a function of the agent number and the turn, so every condition
has the same seed on the same task; the per-task table above is the paired comparison. Against the baseline run
on this binary (D, 1 of 8):

| Compared with D (`pilot_D_1`) | Tasks solved only by it | Tasks solved only by D | Same outcome |
|---|---|---|---|
| D on `build-p0` (same condition, other binary) | 3 | 0 | 5 |
| T512 | 3 | 0 | 5 |
| T16384 | 3 | 0 | 5 |
| DYN | 2 | 0 | 6 |
| T8192 | 1 | 0 | 7 |
| AIR | 0 | 0 | 8 |
| AIRI | 1 | 1 | 6 |

* The first row is the calibration: the same condition against itself differs by three tasks. T512 and T16384
  differ from D by exactly as much. A sign test on 3 against 0 gives p = 0.25 two-sided even without that.
* Three tasks carry every difference (custom-memory-heap-crash, large-scale-text-editing, rstan-to-pystan); each
  was solved in 3 or 4 of the 7 runs here, in most cases while being stopped at the time limit. dna-assembly,
  install-windows-3.11, mailman and qemu-startup were solved in none of the seven; fix-ocaml-gc in six.
* The same seed does not make runs repeat: with eight sessions sharing the GPU, command histories part within the
  first commands ([token-ledger.md](token-ledger.md)).

Several runs per condition: two more baseline runs (`pilot_D_2`, `pilot_D_3`) and a second run of each of the six
conditions (`*_r2`) are queued behind the registered runs. Until they exist there is one run per condition and no
estimate of spread other than the baseline pair.

## Observations that do not depend on the solved count

* **Timeouts dominate.** 6 to 8 of 8 agents per condition were stopped by the harness at the task's time limit; at
  most 2 of 8 ended by themselves. Of the 16 solved trials in the seven runs, 9 were solved by an agent that was
  still running at the limit.
* **Thinking share**: 0.76 to 0.80 for every condition with a budget of 3,000 or more or a dynamic budget; 0.58
  for T512. T512 generated the fewest tokens (189,310) and evaluated more prompt tokens than the other
  single-agent conditions (443,420): more, shorter turns.
* **More than half of the prompt tokens evaluated are evaluated again** after a compaction in every single-agent
  condition (0.53 to 0.59).
* No eviction and no memory wait in any run; peak process VRAM 77.6 GiB in all. The GPU was thermally limited for
  51 to 63 % of the samples in the single-agent runs and 91 to 94 % in AIR and AIRI, so tokens per second are not
  comparable between those two groups.

## AIR and AIRI: what inheriting state changed

AIR forks a turn into branches that inherit the lead's KV pages and recurrent state; AIRI is the same runtime with
branches that start from an empty context (`branch_share_state=False`, `branch_adopt_state=False`).

| | AIR | AIRI |
|---|---|---|
| Solved | 1 of 8 (fix-ocaml-gc, at the time limit) | 1 of 8 (large-scale-text-editing, ended by itself, no fork) |
| Thought forks started / finished before the session ended | 7 / 2 | 5 / 3 |
| Branches (including restarts) | 71 (29 restarts) | 71 (35 restarts) |
| Branches the runtime stopped for making no progress | 51 | 68 |
| Forks after which a branch's state was adopted | 0 | 0 (not possible by construction) |
| Generated, all | 365,445 | 319,197 |
| of which in branches | 254,262 (70 %) | 221,947 (70 %) |
| Prompt tokens evaluated, all | 708,589 | 997,493 |
| of which in branches | 478,524 | 799,464 |
| Prompt tokens evaluated per branch | 6,740 | 11,260 |
| Tokens branches inherited without evaluating them | 945,651 (13,319 per branch) | 0 |
| Agents' wall time (s), first session start to last session end | 3,602 | 3,601 |
| Job wall time including the official verifier (s) | 4,318 | 3,660 |

* **Computation.** With the same number of branches, inheriting state cut the prompt tokens a branch evaluated by
  40 % (6,740 against 11,260) and the run's total by 29 %. 945,651 tokens of history reached branches as shared
  pages and state instead of being evaluated. That is the measured effect of inheritance in this pair.
* **Success.** Both solved one task, different ones. The task AIR solved was solved by six of seven conditions;
  the task AIRI solved was solved without a fork. Neither run shows a task solved because of a fork.
* **Search efficiency.** In both runs 70 % of the generated tokens went to branches, no fork ended with a verified
  branch, and most branches were stopped for making no progress and restarted (51 of 71 and 68 of 71). Both spent
  1.5 to 1.7 times the baseline's generated tokens for the same or a lower solved count: 365,445 and 319,197
  tokens per solved task against 47,328 to 210,271 for the single-agent conditions. In these two runs the fork is
  a cost without a measured benefit, with or without inheritance.
* Not established: whether inheritance changes what branches find. Fewer AIR branches were stopped for making no
  progress (51 against 68), which is one run each and not separated from the difference in which tasks forked
  (AIR forked in five tasks, AIRI in three).
* Measurement limits in this pair: the per-class split of prompt tokens is inconsistent by 3 to 5 % in sessions
  with forks (`unclassified` -20,408 and -49,133; totals are the scheduler's and exact). Which branch's files a
  finished fork adopted is kept only for the last fork of a session, so an adoption rate over files cannot be
  given; the rate over state is 0 of 7. Both need a change to the binary and are left until the comparison is
  complete. AIR's run took 700 s longer than the others; why has not been looked at.

## Success at an equal token budget

Not available yet. Success at a budget is reported only from runs that were stopped at that budget and then
scored. The tables that earlier reports derived from the final result of runs without a budget
(`pilot_budget_report.py`, `scaling_curve.py`) are withdrawn. Queued behind the repeats: baseline, T512, AIR and
AIRI with `token_budget` 20,000 generated tokens per task (all branches count), stopped by the runtime and scored
by the official verifier (`*_tok20k`).

## Baseline repeats and task-by-task view (2026-12-21)

Tables: [figures/pilot_task_comparison.md](figures/pilot_task_comparison.md) (solved per task and run, the three
baseline runs side by side, activity per run) and [figures/explore_vs_think.md](figures/explore_vs_think.md)
(commands before the first write, command classes, tokens per command), made by `scripts/pilot_task_comparison.py`
and `scripts/explore_vs_think.py` from the stored trial records.

* The same baseline condition solved 1, 3 and 2 of 8 in three runs. Every other condition has one run and lies in
  or next to that range (1 to 4), so no condition is ranked here.
* Only four tasks were ever solved: fix-ocaml-gc 9 of 10 runs, large-scale-text-editing 6, custom-memory-heap-crash
  5, rstan-to-pystan 3. The other four were solved in no run.
* T512, mailman: no score. The official verifier ran into its own limit of 1,800 s and wrote no result; the agent's
  last command (`timeout 300 python3 eval.py`) had not returned when the agent was stopped. Whether that caused the
  verifier to hang is not established. The trial counts neither as solved nor as failed: T512 is 4 of 7 scored.
* `pilot_D_2` first reported 0.009 GPU-hours: the summary script read the run's duration from a last telemetry
  line cut short by the server's stop. Fixed in the script; re-summarising all 15 runs with telemetry changed only
  this one by more than one sample ([telemetry_resummary_diff.csv](../results/dev_comparison/telemetry_resummary_diff.csv)).

## Queue (2026-12-21 08:00)

1. Done: long-context load test at 65,536 positions with 4, 8 and 16 contexts; all three ended normally
   ([vcm-memory-pressure-p0.md](vcm-memory-pressure-p0.md), section 6).
2. Registered plan 3 (DYNP, TM, DYNT, AIRP): DYNP ran (07:34–08:35; 2 of 8 solved, 206,937 generated tokens,
   0.867 GPU-busy hours; one run, not yet compared). **The sweep then stopped with a script error before TM**:
   `scripts/think_sweep.sh` matched the name `TM` with its `T<number>` pattern and produced invalid options. No
   TM run was started, so no result is affected. The pattern order is fixed; TM, DYNT and AIRP now run after the
   baseline repeats with the same binary, server arguments and output directory. The order of plan 3 therefore
   differs from the registered one (DYNP before the repeats, the other three after); conditions are unchanged.
3. Baseline repeats `pilot_D_2`, `pilot_D_3`.
4. Verification of `build-btf` (tests only); then the short tests of branch `vcm2` (tier checks, and the load
   matrix only if they pass; [vcm-v2-design.md](vcm-v2-design.md)), which are not agent runs; then the second run
   of T512, DYN, T8192, T16384, AIR, AIRI.
5. Token-budgeted runs.
6. After all of the above and only if its preconditions hold: the separately registered fork comparison
   ([btf-experiment-protocol.md](btf-experiment-protocol.md)).

## Second runs and the 20,000-token arm (2026-12-21/22, measured)

Same eight pilot tasks, same binary (`build-ledger`), one more run per condition (`_r2`), and
four conditions with every task stopped at 20,000 generated tokens (`_tok20k`, scored at that
point). Tasks solved out of 8; in brackets the share of GPU samples that were thermally limited.

| condition | run 1 | run 2 | generated (run 1 / run 2) | re-prefill share |
|---|---|---|---|---|
| D (baseline, three runs) | 1 (51 %) | 3 (73 %), 2 (61 %) | 210,271 / 226,378 / 216,777 | 0.57 to 0.59 |
| T512 | 4 (63 %) | 5 (52 %) | 189,310 / 178,387 | 0.54 to 0.56 |
| DYN | 3 (52 %) | 1 (49 %) | 204,730 / 204,482 | 0.54 to 0.55 |
| T8192 | 2 (51 %) | 2 (50 %) | 206,378 / 198,848 | 0.55 to 0.61 |
| T16384 | 4 (54 %) | 2 (49 %) | 213,119 / 210,334 | 0.53 to 0.55 |
| AIR | 1 (91 %) | 1 (97 %) | 365,445 / 390,903 | 0.51 to 0.53 |
| AIRI | 1 (94 %) | 2 (89 %) | 319,197 / 304,829 | 0.36 to 0.37 |

| 20,000-token arm | solved | generated | run with verifier |
|---|---|---|---|
| T3000 | 1 | 145,754 | 1,672 s |
| T512 | 4 | 124,754 | 2,372 s |
| AIR | 1 | 164,322 | 1,651 s |
| AIRI | 0 | 183,055 | 1,778 s |

Reading: the baseline alone ranges from 1 to 3 solved over three runs, so a difference of two
tasks between conditions is inside what one condition does by itself. T512 is the only
condition above the baseline's range in both of its runs (4 and 5) and in the token arm (4);
with two runs and eight tasks that is an observation to be repeated, not a ranking. No
condition shows a gain from a larger thinking budget. The adaptive conditions generate 1.5 to
1.8 times the baseline's tokens without solving more.
