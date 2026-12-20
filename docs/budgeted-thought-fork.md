# Budgeted Thought Fork (BTF)

Status 2026-12-21: designed and implemented behind a flag (`btf`, off by default) in the working tree; built as
`build-btf`. **Not yet run on the GPU**: the GPU is occupied by the registered comparison, and the verification
(`tests/btf_test.py` and the existing regressions on `build-btf`) is queued behind the baseline repeats. Nothing
below is a measured result. BTF is a separate condition; the thought fork of AIR/AIRI is unchanged, and no
registered condition uses the new code path.

Why: [thought-fork-failure-analysis.md](thought-fork-failure-analysis.md). State inheritance cut the prompt tokens
a branch evaluates by 40 %, but the fork spent 70 % of the generated tokens and returned nothing.

## Mechanism

1. **When.** Only when the lead is stuck by the runtime's existing rule *and* has already changed a file or run a
   check of its own (AIR forked during ordinary reading, 86 s into a task). Only while the task's fork budget has
   room for a first rung and a report for at least two branches; otherwise the turn simply goes on
   (`btf_skipped_no_budget`).
2. **Plan.** In a copy of its own state (shared pages, released at once) the lead names 2 to 4 (`btf_branches`,
   default 3) materially different hypotheses, each with a concrete check: a command to run or an observation to
   make whose outcome would confirm or refute it. Form: `<hypothesis> || CHECK: <check>`. Fewer than two usable
   lines: no fork (`btf_skipped_no_plan`). Hypotheses and checks are stored per branch.
3. **Branches.** One hypothesis per branch. A branch inherits the lead's attention pages and recurrent state at
   the fork point (nothing is evaluated again; a recurrent state is only ever used for exactly the prefix it was
   computed from) and gets its own copy of the workspace. Its instructions: run the check first, change files only
   as far as the hypothesis needs, run its own test after each change, and say so if the hypothesis is refuted.
   Its thinking bound per turn is its own (`btf_think_budget`, default 4,096, fixed), independent of the lead's
   tier, and is not shortened to save budget.
4. **Successive halving.** Allotments are in generated tokens. Rung 1 gives every branch `btf_rung_tokens`
   (default 3,000). A branch that has spent its allotment waits **at its next turn boundary** with its context and
   state intact; no turn is cut and no thinking block is closed by force. When every live branch waits or has
   ended, the runtime ranks them, the better half (rounded up) continues with twice the previous allotment, the
   others are stopped. The last branch gets what is left of the fork budget. There are no restarts.
5. **Ranking by evidence, not text.** Score = 4 if the branch's last own check exited 0, + 2 if it changed a
   file, + 1 per own check run (at most 2), + 0.25 per file looked at (at most 4), − 1 per consecutive repeat of
   the same error (at most 3). Ties: fewer tokens. The number of tokens written or thought never raises the
   score. The inputs and the decision of every rung are recorded (`btf_evals`). The checks are the agent's own
   commands in its own copy; the official verifier is never run and never visible.
6. **Budget.** All forks of a task together (plan, branches, reports) may spend `btf_share` of the task's
   generated-token budget (`token_budget` of the session, or `btf_task_tokens` when the run has none; without
   either there is no fork). Candidates for comparison: 10, 20, 30 % (`BTF10`, `BTF20`, `BTF30`). When the fork's
   tokens reach the bound every branch stops at its next turn boundary and control returns to the lead. The bound
   can therefore be exceeded by at most one turn per branch; the excess is measured (`btf_generated` against
   `btf_cap`), not hidden.
7. **What comes back.**
   * A branch that ended by itself with its own test passing: its workspace becomes the workspace and the lead
     continues in its context and state (`btf_adopt_solved`).
   * Otherwise the best branch whose last own check passed after it changed something: same adoption, recorded
     separately as partial (`btf_adopt_partial`).
   * Otherwise nothing is adopted; the lead continues from its state before the fork in its own workspace
     (`btf_findings_only`).
   * In every case each stopped branch writes its findings from its own state before it is released (at most
     `btf_report_tokens`, default 160, counted in the budget): `VERDICT: confirmed / refuted / open`, what it
     established and the evidence, what failed and why, which files hold a change worth keeping. The lead
     receives, per branch: hypothesis, number and last exit of its checks, files changed, findings. A refuted
     hypothesis is a result.
   Adoption of state and workspace and the return of findings are different columns in the record
   (`btf_branch_log[].outcome`).

## What is recorded

Per session: `btf_forks`, `btf_skipped_no_budget`, `btf_skipped_no_plan`, `btf_branches`, `btf_rungs`,
`btf_eliminated`, `btf_adopt_solved`, `btf_adopt_partial`, `btf_findings_only`, `btf_generated`, `btf_plan_tokens`,
`btf_report_tokens`, `btf_cap`, `btf_prompt_evaluated`, `btf_inherited`, `btf_s`, `btf_evals[]` (fork, rung,
branch, generated, checks, checks passed, last exit, changes, files seen, same-error count, score, decision) and
`btf_branch_log[]` (hypothesis, check, status, verdict, findings, generated, prompt evaluated, inherited, rungs,
outcome). Branches also appear in the server-side ledger as before, so their tokens are counted whether or not the
session ends normally.

## Known limits of the design

* Branches share everything outside their copy of the workspace: processes, `/tmp`, absolute paths. The branch is
  told not to touch the lead's workspace; nothing enforces it. A task whose state lives in a running process
  (install-windows-3.11) cannot be branched safely this way.
* The score is a fixed rule over coarse evidence. A branch can pass a weak check of its own. Whether the ranking
  picks useful branches is what the evaluation has to show.
* A branch waiting between rungs keeps its sequence slot and memory.
* The budget is enforced at turn boundaries (see 6).

## Evaluation plan (not started)

After DYNP, TM, DYNT, AIRP and the baseline repeats are in: BTF10, BTF20 and BTF30 against the baseline and AIR on
the same tasks, (a) at the same total generated-token budget per task, enforced by the runtime and scored at the
stop, and (b) at the official time limits. Several runs per condition; the spread of the baseline between runs is
the yardstick. The official verifier scores finished trials only.
