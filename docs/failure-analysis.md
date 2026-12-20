# What the agents were doing when the budget ran out

`scripts/failure_analysis.py <job dir>` reads each trial's own command trace (commands run in the task container,
exit codes, the head of their output) and the runtime's counters. It never reads the grading tests or their
results. Every column is a heuristic over shell commands:

| Column | Rule |
|---|---|
| wrote_code | a command that writes a file (the runtime's write_file, `cat > f <<`, `tee`, `sed -i`, `patch`, redirect into the workspace) |
| ran_own_checks | a command that runs a test runner, a compiled program, or a Python script or snippet |
| pytest_series | pass counts in pytest-style summaries the agent itself saw (its own tests only) |
| file_fetches_incl_runtime | file fetches in the trace, per path; they include the runtime re-reading files to rebuild its file pages after a compaction |
| agent_rereads_after_paging_out | the runtime's counter: the agent asked again for a whole, unchanged file that a compaction had removed from its context |
| same_error_* | failed commands grouped by their last error line with numbers removed |
| think_share | tokens inside deliberation / all generated tokens |
| class | first match of: no code written; deliberation >= 60 % with fewer than 20 commands; code never checked; one error four times; no code change after 60 % of the time; otherwise "still writing and checking at the limit" |

Limits: a task whose product is not a source file (a data file written by a Python snippet) can be counted as
"no code written"; "checks" include any Python run. Read the columns, not just the class.

## Condition A of the development comparison (conventional configuration, 45 minutes per task)

Job `V2-CUR_dev8_20261220_1523`: 8 Terminal-Bench 4.1 development tasks at once, context budget 12,000 with
compaction, 2,700 s and 120,000 generated tokens per task. **0 of 8 solved; all eight ended at the time budget.**
This is a runtime-efficiency measurement, not an intelligence evaluation, and not an official score (the official
limit of these tasks is 8 hours).

| Quantity | bun-sourcemap-leak | gsea-proteomics | ks-solver-cpp | layout-config-recreation | pretrain-shard-corruption | takens-embedding-lean | vf2-speedup-networkx | wdm-design |
|---|---|---|---|---|---|---|---|---|
| turns | 17 | 54 | 19 | 60 | 26 | 24 | 33 | 25 |
| generated tokens | 32,023 | 31,366 | 32,015 | 30,765 | 31,907 | 31,859 | 31,968 | 31,835 |
| tok/s of this agent | 11.9 | 11.6 | 11.9 | 11.4 | 11.8 | 11.8 | 11.8 | 11.8 |
| own commands | 17 | 56 | 6 | 58 | 32 | 24 | 26 | 25 |
| write commands | 2 | 0 | 1 | 5 | 0 | 5 | 3 | 0 |
| first / last write (share of time) | 0.18 / 0.29 | - | 0.60 / 0.60 | 0.14 / 0.98 | - | 0.12 / 0.95 | 0.10 / 0.87 | - |
| check commands (non-zero exit) | 0 | 22 (2) | 2 (0) | 32 (5) | 12 (2) | 16 (0) | 8 (2) | 19 (1) |
| fetches of the most-fetched file (agent and runtime) | 7 | 11 | 9 | 4 | 3 | 8 | 10 | 4 |
| agent re-reads of a file lost at compaction | 0 | 0 | 3 | 0 | 0 | 4 | 0 | 0 |
| most repeats of one error | 0 | 1 | 0 | 2 | 1 | 1 | 1 | 1 |
| share of tokens in deliberation | 0.77 | 0.72 | 0.67 | 0.56 | 0.81 | 0.90 | 0.79 | 0.84 |
| deliberations closed by the runtime | 7 | 1 | 6 | 0 | 3 | 9 | 5 | 7 |
| discarded tokens | 6,757 | 163 | 9,786 | 44 | 363 | 739 | 83 | 1,905 |
| compactions | 6 | 5 | 5 | 12 | 8 | 8 | 6 | 5 |
| longest gap between commands (s) | 348 | 265 | 766 | 166 | 393 | 316 | 420 | 378 |
| class | mostly deliberation | no code written | mostly deliberation | writing and checking at the limit | no code written | writing and checking at the limit | writing and checking at the limit | no code written |

What this shows:

* **The budget, not a defect, ended every run**: with eight agents sharing the GPU each one generated about
  12 tokens per second, so 45 minutes is 32,000 tokens: 17 to 60 turns.
* **56 to 90 % of those tokens were deliberation.** Three agents were still changing and checking code in the
  last 15 % of the time; two had written code once and then deliberated; three wrote no source file (two of them,
  `gsea-proteomics` and `wdm-design`, were running analysis commands throughout, see the limit above).
* **No error loops**: no error message occurred more than twice. No pytest-style pass counts appeared in any
  trace, so there is no pass-rate trend to report for these tasks.
* **Information lost at compaction, as far as it is visible**: the agent asked again for a whole unchanged file
  that a compaction had removed in two tasks (3 and 4 times, 24,645 characters in `ks-solver-cpp`); in the other
  six never. The 5 to 12 compactions per task cost mainly recomputation (29 to 200 s of rebuild per task), not
  re-reading. What was lost from deliberation cannot be seen in a command trace.
* Gaps of 3 to 13 minutes between two commands are single long deliberations at 12 tokens per second.

The raw table is written beside each job as `failure_analysis.csv` and `.md`.
