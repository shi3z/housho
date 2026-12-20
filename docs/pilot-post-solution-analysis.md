# Two pilot tasks that were solved but ran into the time limit: what the agents did at the end

Pilot baseline `pilot_D_1` (mode D, 8 pilot tasks of the development pool, official time limits, binary `build-p0`):
4 of 8 tasks passed the official verifier. Two of the four, `large-scale-text-editing` and `rstan-to-pystan`, did
not end by themselves: the harness stopped their agents at the task's time limit and the verifier then passed what
was in the container. This note reconstructs, from each agent's own command history, when the final state of the
workspace existed and what the agent did after that.

Sources: the command trace and the archived conversation the server keeps per session
(`serve/s<N>/session.json`, `serve/s<N>/memory/segments.log`), and the task text the agent was given. No verifier
output was read, and the verifier was never run at intermediate points: **whether an earlier state would have passed
is not known**. "Solved" below always means the state at the time limit.
Reproduce the table: `python3 -I scripts/post_solution_analysis.py results/official_benchmarks/dev_ladder/pilot_D_1`
(raw: `results/dev_comparison/pilot_D_1/post_solution.{md,csv}`).

| Task | Limit (s) | Last change of the workspace (s) | Share of the limit after it | Commands after it | Generated tokens after it (estimate) | of |
|---|---|---|---|---|---|---|
| large-scale-text-editing | 1,200 | 583 | 51 % | 8 | about 7,700 | 14,733 |
| rstan-to-pystan | 1,800 | 1,321 (start of the final run; its output files were complete by about 1,530) | 27 % | 8 | about 4,500 | 18,299 |

The token figures are estimates: that run kept no per-turn record, so the session's tokens are divided by the model
time before and after the moment. From the ledger binary on, per-turn records make this exact
([token-ledger.md](token-ledger.md)).

## large-scale-text-editing

The task asks for `/app/apply_macros.vim`, three Vim macros that turn `input.csv` into `expected.csv`.

| Time (s) | What the agent did | What it saw |
|---|---|---|
| 6 – 236 | looked at both files, checked the line format | every line matches one pattern |
| 260 – 299 | tried the macros on 20 lines, compared four ways to upper-case | two of them correct |
| 337 – 357 | wrote `/app/apply_macros.vim`, ran it on a copy of the whole file | `BYTE MATCH` against `expected.csv`, exit 0, 19.6 s |
| 507 | looked for test files in the container | none |
| 543 – 584 | rewrote the script so that a second run changes nothing, ran it twice | `MATCH after run1`, `MATCH after run2` |
| 616 | read its script again | unchanged |
| 850 – 1,056 | in `/tmp`: a one-macro variant with fewer keystrokes, timed against the three-macro one (15.9 s against 16.5 s) | both match |
| 1,200 | stopped by the time limit, in the middle of a turn | |

From 584 s the deliverable did not change (same size and modification time at 616 s and 1,056 s). The agent had
checked every success criterion the task states (file exists, only allowed commands, exit status 0, byte-for-byte
match) by 357 s, and again by 584 s. The remaining 616 s went into a shorter variant that it measured but never
wrote to the deliverable, and it never said it was done. One turn in that stretch took 234 s of model time
(616 s to 850 s) for a single command.

This is unnecessary continued work in the plain sense: nothing done after 584 s changed the result, and the task's
own criteria had been checked. What the agent lacked was a decision to stop, not information.

## rstan-to-pystan

The task asks for a PyStan translation of an R script, to be run so that four result files are written.

| Time (s) | What the agent did | What it saw |
|---|---|---|
| 12 – 528 | read the R script, installed a compiler and PyStan 3.10.0, read PyStan's sampling arguments in its source | |
| 745 – 762 | wrote `/app/pystan_analysis.py` (twice) | |
| 776 – 1,080 | first run in the background, waited | sampling slower than expected |
| 1,174 – 1,252 | read how PyStan returns draws, rewrote the script three times | |
| 1,321 | started the final run in the background | |
| 1,371 – 1,531 | waited for it (two sleeps) | all four result files written |
| 1,575 | counted warnings in the log, per-chain means | chains agree |
| 1,653 | PyStan version, warnings, the result files again | |
| 1,709 | array shapes and means once more | |
| 1,744 | wrote a "Final:" note to its memory | |
| 1,800 | stopped by the time limit | |

Here the deliverable was only complete at about 1,530 s, when the final run had written its files; before that the
work was necessary. The last 270 s (15 % of the limit) were four read-only checks of results that were already
there, and a closing note. That is a slow ending rather than wasted work: the agent was finishing, and the limit
arrived first. Had the final answer come right after the first check at 1,575 s, the session would have ended about
225 s earlier with the same workspace.

## What this says, and what it does not

* Both sessions held their final workspace well before the limit (51 % and 15 – 27 % of it). In both, the agent's
  own checks had already shown the result it was after.
* The first case is continued work after the stated criteria were met; the second is verification that ran long.
  They need different responses, and one case of each is not a rate.
* It does not show that stopping earlier is safe in general. The same history looks identical for an agent whose
  early state is wrong: the verifier was not consulted, and must not be.
* The cost is not only these two sessions' tokens. Eight tasks shared one GPU; a session that goes on after its work
  is done takes batch rows from the other seven. That effect was not measured.

## Consequence for the research plan

When to end is now a question of the adaptive runtime next to when to think longer, when to fork and when to stop
thinking. A rule for it has to use only what the agent can see: the task's stated criteria, the agent's own checks,
and whether its recent commands changed anything. Signals this analysis suggests looking at, none of them tested:

* the deliverable unchanged over several turns while the agent's own check of the stated criteria passes;
* turns that only read or re-measure;
* a long thinking turn that ends in a command which changes nothing.

Nothing of this is implemented, and the registered comparison conditions (D, DYN, T512, AIR, T8192, T16384, AIRI,
DYNP, TM, DYNT, AIRP) are not changed by it. The ledger's per-turn records and
`scripts/post_solution_analysis.py` are the measurement for it: time and tokens after the last change of the
workspace, per task and condition.

Limits of the script: it recognises changes by the form of the command (the runtime's file writes, and redirects,
copies, moves, in-place edits and removals under the workspace). A task whose result lies outside the workspace
(`mailman`: system configuration) or is produced by a build shows no change or a misleading one; for those the table
has to be read with the command history.
