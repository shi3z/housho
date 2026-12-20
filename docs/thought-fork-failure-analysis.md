# Why the thought fork of AIR did not help: the 71 branches of the pilot run

Source: `results/dev_comparison/sweep_pilot_ledger/AIR` (ledger) and the agents' command histories of
`pilot_think_AIR` on `build-ledger` (one run, eight pilot tasks, tuning data). Method:
`scripts/fork_failure_analysis.py`, which assigns each command the runtime ran in a branch's copy of the workspace
to that branch. Raw tables: `docs/figures/air_fork_analysis_branches.csv` (one row per branch),
`docs/figures/air_fork_analysis_forks.csv`. No verifier output is read. The classification of commands (writes,
checks) is by pattern and is approximate; counts of tokens, turns and times are exact.

The hypotheses the lead named for its branches were not stored by this binary (only their token count, 1,686),
so what a branch was told cannot be compared with what it did. That is itself a finding.

## The forks

| Task | Fork | Start (s) | End (s) | Open at session end | Initial branches | Restarts | Generated | Share of session | Branches that wrote | with a check that exited 0 | ended done | Median turns | Median life (s) | Mean highest command overlap | Mean highest overlap of files named |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fix-ocaml-gc | 1 | 86 | 786 | 0 | 6 | 6 | 24198 | 0.25 | 1 | 1 | 0 | 9 | 157 | 0.51 | 0.76 |
| fix-ocaml-gc | 2 | 2771 | 3600 | 1 | 8 | 8 | 52808 | 0.55 | 0 | 15 | 0 | 9 | 323 | 0.27 | 0.51 |
| install-windows-3.11 | 1 | 1838 | 3339 | 0 | 11 | 11 | 102443 | 0.83 | 18 | 21 | 0 | 9 | 379 | 0.35 | 0.48 |
| install-windows-3.11 | 2 | 3597 | 3601 | 1 | 8 | 0 | 5 | 0.0 | 0 | 0 | 0 | 1 | 3 | 0.0 | 0.0 |
| rstan-to-pystan | 1 | 1218 | 1800 | 1 | 4 | 2 | 26578 | 0.69 | 0 | 0 | 0 | 5 | 555 | 0.07 | 0.18 |
| mailman | 1 | 864 | 1800 | 1 | 3 | 1 | 32219 | 0.79 | 0 | 1 | 0 | 7 | 936 | 0.22 | 0.32 |
| large-scale-text-editing | 1 | 530 | 1200 | 1 | 2 | 1 | 14325 | 0.76 | 3 | 1 | 0 | 9 | 415 | 0.31 | 0.58 |

71 branches in 7 forks of 5 tasks: 42 started with the fork, 29 were restarts. 252,576 generated tokens in
branches (69 % of the run's 365,445), 76 % of them thinking; 73,936 in restarts. 70 branches ended cancelled, one
with status `budget`; none ended by declaring the request done.

## The questions

**Do branches duplicate each other?** Largely yes. The set of files a branch names overlaps with that of another
branch of the same fork by 0.45 on average (Jaccard; 0.76 in the first fork of fix-ocaml-gc, 0.51 in its second,
0.48 in install-windows-3.11, 0.58 in large-scale-text-editing); 29 of 71 branches are at 0.5 or more. 51 of 71
begin with the same orientation commands (`pwd`, `ls`, line counts, a grep for the same identifiers). In the
second fork of fix-ocaml-gc most branches print the same forty lines of `runtime/shared_heap.c` first. Exact
command text is shared less (0.29) because every branch words its command slightly differently.

**Do branches repeat the lead's failures?** Not literally: no branch re-issued a command the lead had failed with,
and the share of commands the lead had already run is 0.00. What they repeat is the lead's exploration: a branch
inherits the lead's context and still spends its first turns re-reading the workspace.

**Is "no progress" declared too early?** Yes. A branch is stopped after 8 turns without a file change or a new
test outcome. 37 of the 51 branches that ended before their session ended have exactly 9 turns and 5 have 8: the
rule is in effect a fixed length. Median life 323 s, median 3,066 generated tokens, about 350 per turn. A branch
that opens with three or four orientation turns has four or five turns left to change something.

**Does a branch get a concrete verification target?** No. The note it receives is "Complete the request, test
it, then give your final report", plus one line of attack of at most 30 words. Nothing says what observation
would confirm or refute that line.

**Are useful partial results discarded?** Yes. Of the 51 branches that ended before their session did, 35 ran at
least one check that exited 0 and about 20 changed files in their copy (17 did both). None of it reached the
lead: a branch is kept only if it ends by itself with a passing test, and for every other branch the lead is
told only "ended early (no progress)". The copy of the workspace is deleted.

**Are restarts close to unbounded search?** They are bounded, and the bound is always reached: a fork of n
branches may start n more. Every fork that had the time used all of them (6+6, 8+8, 11+11). A restart begins
again at the fork point with a list of how earlier attempts ended, and re-orients in the same way. The second
fork of install-windows-3.11 started 3 s before the task's time limit.

**Something the questions did not ask: branches are not isolated.** 33 of 71 branches ran at least one command
that names the lead's workspace (`/app`) instead of their copy (122 of 709 commands). In install-windows-3.11 all
22 branches drive the same running virtual machine through the lead's scripts: they interfere with each other
and with the lead's state, and nothing a single branch observes there belongs to its own hypothesis.

**When forks start.** The first fork of fix-ocaml-gc started 86 s into the task, before the lead had changed or
tested anything: the rule that triggers a fork (turns without a file change or a new test outcome) fires during
ordinary reading.

**Why the AIR run took 700 s longer.** Not the fork. All agents ended at their time limits as in every other
run. The official verifier of fix-ocaml-gc then ran for 11 min 40 s (18:08:52 to 18:20:32 UTC in the trial's
result file), with the GPU idle; it took 5 min 5 s in the T16384 run and 1 min 9 s in the AIRI run, where the task
failed early. Why the verifier was slower here was not investigated (processes left behind by branches in the
task's container are a possibility, not a finding). `compare_conditions.py` now measures GPU time from the first
session's creation to the last session's end, so verifier time no longer enters "solved per GPU-hour"; with that
the AIR run is 3,601 s like the others.

## What follows for a next design

| Observed | Consequence for [Budgeted Thought Fork](budgeted-thought-fork.md) |
|---|---|
| Branches re-explore and overlap | each branch gets a different hypothesis and its own check; the hypotheses are stored |
| No verification target | the check is part of the plan and of the branch's instructions |
| Fixed 8-turn life, restarts until the bound | allotments in tokens in rungs; the better half continues; no restart |
| 69 % of the run's tokens in branches | all forks of a task bounded by a share of the task's budget |
| Partial results thrown away | every stopped branch returns findings; adoption of state and of findings recorded separately |
| Fork during ordinary reading | a fork needs a change or a check of the lead's own first |
| Branches touch the shared workspace | stated to the branch; not enforced (open problem) |
