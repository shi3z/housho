# Fork comparison: no fork, isolated AIR, BTF with two evaluators (registered 2026-12-21, not started)

A separate experiment. It does not change the registered thinking-budget plan
([think-budget-protocol.md](think-budget-protocol.md)) or its queue, and its results are not pooled with those
runs (different binary, different server arguments). Written before any run of these conditions exists.

## Preconditions (all must hold; `scripts/btf_experiment.sh` checks them and refuses otherwise)

1. Isolation regression tests passed on every image of the task set and on the relay
   (`results/btf/isolation/*.json`, no failed check). Status: passed 2026-12-21.
   The same test passed inside trial containers that Harbor itself created, one per task of the set
   (`tests/harbor_isolation_agent.py`, `results/btf/isolation_harbor/*.json`).
2. On the binary to be used (`build-btf`): `same_output_check` against the binary of the registered runs,
   `test_correctness_native` (a fork continues bit-identically to a clean context on the GPU),
   `test_agent_native`, the ledger test and `tests/btf_test.py` (every branch inherits the lead's pages and
   recurrent state; budget; isolation as the runtime uses it) passed (`results/btf/build_btf/`). Status: not
   run yet (needs the GPU). Until then no performance evaluation of BTF starts.
3. The binary is the verified one (SHA-256 equal to `results/btf/build_btf/binary.txt`). A change to the binary
   after verification means verifying again and starting the experiment again, not continuing it.
4. The registered plan has finished: DYNP, TM, DYNT, AIRP, the baseline repeats, the second runs and the
   token-budgeted runs.

## Conditions

All four use the adaptive runtime of AIR with the dynamic thinking budget; they differ only in the fork.

| Condition | Fork | Branch environment | Branch evaluation |
|---|---|---|---|
| `AIRN` | none | – | – |
| `AIRS` | thought fork of AIR, unchanged (up to 16 branches, pruning, restarts) | sandbox per branch; no fork on running state | AIR's own pruning rule |
| `BTFR30` | budgeted fork, 3 branches, bound 30 % | sandbox per branch; no fork on running state | fixed rule |
| `BTFS30` | budgeted fork, 3 branches, bound 30 % | sandbox per branch; no fork on running state | semantic |

One share (30 %) is registered. With a first checkpoint of 3,000 tokens per branch, three branches need a bound of
at least about 10,500 tokens; at the task budget below, 10 % and 20 % would allow one or two branches only.
Other shares are not run in this experiment.

## Tasks, runs, budgets

* Tasks: the 8 pilot tasks of the development set (the set used for all tuning so far). No evaluation task of
  Terminal-Bench 4.1 or SWE-bench Verified is involved. 8 concurrent sessions on one server, as in the pilot.
* Two budget arms, each condition in both:
  * **Equal tokens**: every task stops at 40,000 generated tokens, enforced by the runtime
    (`token_budget`; generated tokens of the lead, plans, branches, evaluations and findings all count; prompt
    tokens are not part of this budget and are reported separately per kind), or at the task's official
    time limit if that comes first. The official verifier scores the environment as it is at the stop. No
    success is attributed to a budget at which the task was not actually stopped.
  * **Equal time**: the task's official time limit only. The fork's bound is the same absolute number as in
    the token arm (30 % of 40,000 = 12,000 generated tokens per task, `btf_task_tokens`).
* Two runs of every cell: 4 conditions × 2 arms × 2 runs = 16 jobs of 8 tasks. Order within a run:
  AIRN, AIRS, BTFR30, BTFS30 in run 1 and the reverse in run 2, so that order and GPU temperature do not line
  up with a condition. GPU temperature and throttling are recorded per job as before.
* Server: `build-btf`, `--seqs 48 --ctx-per-seq 65536 --prefill-chunk 1024`, the environment variables of the
  registered runs. Leads decode greedily with the seeds of the registered runs. Branches of `AIRS` other than
  the first sample at temperature 0.7, as in AIR; branches of BTF decode greedily (they differ by hypothesis).
* The official verifier runs after a trial has ended, as Harbor does it. Nothing of it (tests, results, logs)
  is available to the agent, to branches, to either evaluator or to the knowledge store. The experience store
  is off in all four conditions; nothing is written to it.

## Measures

Per condition and arm: tasks solved per run and per task (paired: same task, same seed); total generated tokens
including every branch, plan, evaluation and findings report; evaluation prompt tokens; tokens per solved task;
tasks solved per GPU hour (agents' wall time, verifier excluded); thinking share; prefill re-evaluated; forks
made and forks refused by reason (budget, plan, room, isolation, running state); branches, checkpoints,
eliminations; adoption by kind (solved, partial, findings only); share of generated tokens spent in forks;
whether the lead read the stored findings and whether a later fork avoided a refuted hypothesis (as far as the
session record shows it); timeouts and self-ended sessions; for BTFS30, the agreement between the semantic ranking
and the rule's ranking at the same checkpoints (both scores are recorded for every evaluation).

## Reading the result

The baseline of the pilot varied between 1 and 4 solved tasks of 8 across runs of the same condition. With two
runs of 8 tasks per cell this experiment can show large effects and mechanisms (does the fork stay within its
bound, are findings returned and used, does isolation remove the interference seen before); it cannot establish
a small difference in success rate. Differences are reported per task with both runs side by side, and a
difference within the spread of the repeated baseline is reported as no difference. A condition is not called
better on the basis of one run.

Failed runs, timeouts, out-of-memory conditions and defects of the harness are kept with their cause. If a
defect of the implementation is found during the experiment, the affected jobs are kept and marked, the fix
goes through the preconditions again, and the experiment restarts under a new job tag.
