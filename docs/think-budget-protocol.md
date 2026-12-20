# Thinking budget and action-guided reasoning: protocol

Written and committed before any run of the sweep finished. Results go into
[action-guided-reasoning.md](action-guided-reasoning.md) when they exist.

## Why

In the first development run 56 to 90 % of the generated tokens were deliberation and single deliberations kept
an agent away from its tools for 3 to 13 minutes ([failure-analysis.md](failure-analysis.md)). The question is
whether short deliberation with frequent small actions solves more than long deliberation, for the same model.

## Conditions

| Id | Deliberation per turn |
|---|---|
| T256, T512, T1024, T3000, T8192 | fixed budget. At the budget the runtime appends a closing sentence inside the deliberation and the turn continues in the same context: no output is cut and no state is discarded |
| RA | adaptive: paused at 2,000, extended while it still adds new content, at most 16,000 |
| AG512 | action-guided: 512 on ordinary turns, 4,096 on the first turn and when stuck (three turns without a file change or new test outcome, or two failing test runs in a row); system prompt asks for small checkable steps |
| AIR | adaptive intelligence runtime: AG512, and when the work stops moving the runtime escalates one step per turn: pointer to the experience archive (if one is attached), long thinking budget, thought fork into 2 to 16 distinct branches (as batch slots and attention memory allow, pruned and restarted by the branches' own checks), then continues in the adopted branch's state and returns to short turns |
| AIRI | control for AIR: the same, but branches start from scratch and nothing is inherited |

T3000 is the baseline (what every earlier run used).

## Task sets (benchmarks/experience/training_set.json, split fixed on 2026-12-20)

* **pilot** (8 Terminal-Bench 2.0 tasks): tuning only. Never reported as an evaluation.
* **ladder** (32): the development evaluation. Not used for tuning.
* **train** (47): experience memory only. Never evaluated.
* Terminal-Bench 4.1 tasks are used for neither.

## Stage 1: pilot

Every condition runs all 8 pilot tasks, 8 at a time, each task with its own official time limit, no token
budget, same engine configuration (`scripts/think_sweep.sh`). Order: T3000, AG512, T512, AIR, T1024, T256, T8192, RA, AIRI (AIR and AIRI run here as functional checks
without an experience store; they do not enter the stopping rules).

Stopping rules:

1. A run in progress is never cut; a condition is judged only on a finished run of all 8 tasks.
2. T256 is not run if T512 solved fewer tasks than both T1024 and T3000.
3. T8192 is not run if T3000 solved fewer tasks than both T1024 and T512.
4. RA and AG512 always run.
5. Skips are decided by `scripts/think_sweep_gate.py` and logged in `sweep_decisions_pilot.txt`.

## Stage 2: development evaluation (32 tasks)

Promoted from the pilot: T3000 always; the two other conditions with the most pilot tasks solved (ties: fewer
generated tokens per solved task, then shorter mean time). AIR and AIRI are added to stage 2 after a functional
check on pilot tasks. Each promoted condition runs twice, independently:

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
