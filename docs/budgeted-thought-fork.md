# Budgeted Thought Fork (BTF)

Status 2026-12-21: second version, implemented behind session options (`btf`, `branch_isolation`; both off by
default) in the working tree and built as `build-btf`. **The fork itself has not run on the GPU yet**: the GPU is
occupied by the registered comparison, and the verification (`tests/btf_test.py` and the existing regressions on
`build-btf`) is queued behind the baseline repeats. What is tested so far is the isolation layer, without the
GPU ([branch-isolation.md](branch-isolation.md)). Nothing below is a measured result about tasks. BTF is a
separate condition; no registered condition uses the new code path, and with the options off the thought fork of
AIR/AIRI runs the code it ran before.

Why: [thought-fork-failure-analysis.md](thought-fork-failure-analysis.md). State inheritance cut the prompt tokens
a branch evaluates by 40 %, but the fork spent 70 % of the generated tokens and returned nothing.

Changes from the first version (which was never run): branches run in sandboxes instead of directory copies; a
fork is refused when the environment has running state; a branch thinks under the lead's own configuration; the
3,000-token allotment is a checkpoint, the bound is separate and hard; a semantic evaluator exists beside the
fixed rule; findings are structured, unlimited by a fixed small number and stored whether adopted or not;
verified facts and refuted hypotheses are kept as knowledge of the task.

## Mechanism

1. **When.** Only when the lead is stuck by the runtime's existing rule *and* has already changed a file or run a
   check of its own (AIR forked during ordinary reading, 86 s into a task). And only if all of these hold;
   otherwise the turn simply goes on and the reason is counted:
   * the task's fork budget has room for a first checkpoint and a findings report for at least two branches
     (`btf_skipped_no_budget`);
   * the server has a free context per branch and one more (`btf_skipped_no_room`);
   * every branch can have a sandbox of its own (`btf_skipped_no_isolation`);
   * the environment has no running processes a branch could not get a copy of (`btf_skipped_live_state`). This
     is the rule for virtual machines and services: execution state that cannot be made independent is not
     forked in parallel.
2. **Plan.** In a copy of its own state (shared pages, released at once) the lead names 2 to 4 (`btf_branches`,
   default 3) materially different hypotheses, each with a concrete check: a command to run or an observation to
   make whose outcome would confirm or refute it. Form: `<hypothesis> || CHECK: <check>`. It is shown what
   earlier forks of the same task established and refuted (5). Fewer than two usable lines: no fork
   (`btf_skipped_no_plan`). Hypotheses and checks are stored per branch.
3. **Branches.** One hypothesis per branch. A branch inherits the lead's attention pages and recurrent state at
   the fork point (nothing is evaluated again; a recurrent state is only ever used for exactly the prefix it was
   computed from) and runs in its own sandbox: the same paths as the lead, its own file system, processes, IPC
   and loopback ([branch-isolation.md](branch-isolation.md)). Its instructions: run the check first, change files
   only as far as the hypothesis needs, run its own test after each change, and say so if the hypothesis is
   refuted.
4. **Thinking.** A branch thinks under the same configuration as the lead: the dynamic tiers, and the probe
   where the lead has it (`btf_think_budget` = 0, the default). A fixed bound per turn can still be set
   (`btf_think_budget` > 0) but is not part of any registered condition. Neither a checkpoint nor the fork's
   bound closes a thinking block or cuts a turn that fits the branch's share.
5. **Checkpoints and successive halving.** A checkpoint is a number of generated tokens at which the runtime
   looks at a branch: first after `btf_rung_tokens` (default 3,000), then after twice as many more, and so on. It
   is not a limit on a turn: a branch that passes it finishes its turn and then waits at the turn boundary with
   its context and state intact. When every live branch waits or has ended, the runtime evaluates them (6), the
   better half (rounded up) continues, the others are stopped; a branch whose hypothesis is refuted is stopped
   as a result, not as a loser. The last branch gets what is left. There are no restarts.
6. **Evaluation.** Two evaluators, selected per session (`btf_eval`), so that they can be compared:
   * `rule` (control). Score = 4 if the branch's last own check exited 0, + 2 if it changed a file, + 1 per own
     check run (at most 2), + 0.25 per file looked at (at most 4), − 1 per consecutive repeat of the same error
     (at most 3). Generates nothing.
   * `semantic`. An evaluation is generated from the branch's own state, with the mechanism of the thinking
     probe: a copy of the branch's context that shares its pages and recurrent state answers a fixed
     six-line form and is released; the branch's context is not touched. The form asks for what has actually
     been observed: `STATUS` of the hypothesis (confirmed, refuted, partly, untested), number of new `FACTS`
     and the most important one, number of explanations `REFUTED`, `EVIDENCE` (reproducible, weak, none, with
     the command or observation), `REMAINING` work (small, medium, large), and `MORE`, the value of giving
     the attempt more budget (0 to 3). Score = 2 × MORE + status (confirmed 2, partly 1, refuted 0.5) +
     0.5 per fact (at most 4) + 0.5 per refuted explanation (at most 2) + evidence (reproducible 1.5, weak 0.5)
     + remaining (small 1.5, medium 0.5). The number of files changed and whether the last own check passed
     enter only as tie-breakers (at most 0.45 together); the number of commands does not enter. `MORE` = 0, or
     refuted with `MORE` ≤ 1, stops the branch. An answer that cannot be read falls back to the rule and is
     recorded as such; so does a checkpoint at which the fork cannot pay for an evaluation.
   In both, ties go to the branch with fewer tokens, and the amount of text never raises a score. Every
   evaluation is recorded with its inputs, its text and the decision (`btf_evals`). The checks are the agent's own
   commands in its own sandbox; the official verifier is never run during a task and never visible.
7. **Budget: two different numbers.**
   * The *bound* of the fork is hard: all forks of a task together may spend `btf_share` of the task's
     generated-token budget (`token_budget` of the session, or `btf_task_tokens` when the run has none; without
     either there is no fork). It covers the generated tokens of the plan, the branches, the evaluations and
     the findings reports. Prompt tokens are not charged to it; they are counted separately per kind (plan,
     branches, evaluations, and what branches inherited without evaluating). Each live branch has a share of
     what is left; the number of tokens a turn may generate is limited by that share, a findings report
     (`btf_report_reserve`, default 400 tokens per branch) and, with the semantic evaluator, an evaluation per
     branch are kept back before shares are computed. When the bound is reached, branches stop and control returns to the lead.
   * A *checkpoint* (5) is only a point of evaluation and can be passed by the remainder of a turn.
   The session's own total (`token_budget`) counts everything as before: lead, branches, plans, evaluations.
8. **What comes back.**
   * A branch that ended by itself with its own test passing: its sandbox is merged into the environment and the
     lead continues in its context and state (`btf_adopt_solved`).
   * Otherwise the best branch whose last own check passed after it changed something: same adoption, recorded
     separately (`btf_adopt_partial`).
   * Otherwise nothing is adopted; the lead continues from its state before the fork in its untouched environment
     (`btf_findings_only`).
   * **In every case every branch returns its findings, and they are kept.** A stopped branch writes them from
     its own state under fixed headings: `VERDICT`, `FACTS` (each with its evidence: the command or file and
     line), `REFUTED`, `FAILED`, `FILES`, `REPRODUCE`, `NEXT`. There is no fixed small limit: the length is
     bounded by `btf_report_max` (default 1,200 tokens) and by what the fork has left. The runtime adds what it
     collected itself: the list of changed paths and the unified diff from the sandbox, and the branch's checks
     with their exit statuses. Each part is stored separately: on disk per branch (`report.md`,
     `findings.json`, `changes.json`, `diff.patch`, `checks.json` under the server's data directory) and as
     three records in the session's memory.
   * The lead receives a short summary per branch (hypothesis, verdict, checks, changed paths, the first
     established fact, the first failure) and the addresses of the three records; it reads a report, a diff or
     the checks with its existing `mem_read` tool when it wants the details. The diff of a branch that was not
     adopted can be applied by the lead.
   Adoption of state and environment and the return of findings are different columns in the record
   (`btf_branch_log[].outcome`).
9. **Knowledge of the task.** Facts with their evidence and refuted hypotheses from every branch go into a store
   that belongs to the one session: it is shown to the planner of later forks ("do not propose again") and to
   their branches, and written to `task_knowledge.jsonl` beside the findings. A fact is marked as checked by the
   runtime only if its evidence names a command that the branch ran with exit status 0; otherwise it is passed
   on as stated by an attempt. This store is not the experience store: it is created with the session, dies
   with it, and no code path writes it to the cross-task experience archive. Development and evaluation
   sessions run with the experience store read-only or off, as before; BTF adds no writer.

## What is recorded

Per session: `btf_forks`, the four `btf_skipped_*` counters and `btf_skipped_no_plan`, `btf_branches`,
`btf_isolated_branches`, `btf_rungs`, `btf_eliminated`, `btf_hard_stops`, `btf_adopt_solved`, `btf_adopt_partial`,
`btf_findings_only`, `btf_generated` (generated tokens charged to the bound), `btf_plan_tokens`,
`btf_report_tokens`, `btf_eval_generated`, `btf_cap`, prompt tokens apart from the bound (`btf_plan_prefill`,
`btf_prompt_evaluated` of branches, `btf_eval_prefill`, `btf_inherited` not evaluated), `btf_s`,
`btf_knowledge_facts`, `btf_knowledge_refuted`, `btf_evals[]` and `btf_branch_log[]` (hypothesis, check, sandbox,
status, verdict, findings and their parsed sections, changes, checks, patch size, addresses, generated, prompt
evaluated, inherited, checkpoints, outcome). Sandbox operations are logged per trial by the harness
(`housho_sandboxes.json`), and every relayed command carries its sandbox in the session trace. Branches appear in
the server-side ledger as before, so their tokens are counted whether or not the session ends normally.

## The existing thought fork with isolation

`branch_isolation` also applies to the thought fork of AIR (harness mode `AIRS`): the same sandboxes, the same
refusal on running state, adoption through the sandbox. Planning, pruning, restarts and budgets of that fork are
unchanged. It is the "isolation-fixed AIR" condition of the registered comparison.

## Known limits of the design

* Running state is not copied; tasks that keep a service or a VM running are not forked at all
  ([branch-isolation.md](branch-isolation.md)). On such tasks BTF equals the no-fork runtime.
* Branches have no outside network.
* The semantic evaluation is the model's judgement of itself. It is asked for observations and their evidence,
  but nothing verifies the answer beyond the two tie-breakers. Whether it ranks better than the rule is the
  question of the comparison, not an assumption.
* The checked mark on a fact is a weak test (the named command ran and exited 0).
* A branch waiting at a checkpoint keeps its sequence slot and memory.

## Evaluation

Registered separately: [btf-experiment-protocol.md](btf-experiment-protocol.md). Not started.
