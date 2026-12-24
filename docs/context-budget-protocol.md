# Context budget comparison (registered 2026-12-24, before any run)

Question: now that many logical contexts fit (VCM3) and physical memory no longer forces compaction, is it better to
avoid compaction by keeping a longer context than to compact at 12,000 tokens and rebuild?

Background (measured, T512, 20,000 generated tokens per task, 8 pilot tasks): 49–51 % of all evaluated prompt tokens
were rebuilds after compaction. `rp48` (lower rebuild target) cut the rebuilt tokens by 49–55 % (share 34–37 %) but did
not meet its adoption rule and is not a default.

## Conditions

Same binary as the T512 runs (`build-ledger`), mode D, `think_budget` 512, `token_budget` 20,000, 8 pilot tasks
(tuning tasks), 8 concurrent, one attempt, two runs (order reversed in the second), start below 70 °C.

| name | `context_budget` | `context_budget_max` | context per sequence |
|---|---|---|---|
| cb12 | 12,000 | 24,000 | 65,536 (the T512 configuration, repeated in this series) |
| cb16 | 16,000 | 24,000 | 65,536 |
| cb32 | 32,000 | 32,000 | 65,536 |
| cb64 | 64,000 | 64,000 | 81,920 |

Nothing else changes. `keep_recent` follows the budget (a quarter of it), as in the server's default.

## What is reported, separately

* cost of keeping a long context: ms per step and tokens/s while busy, mean and largest context length, KV pages in
  use and pages moved to the host (server statistics);
* cost of compaction: number of compactions, tokens evaluated again after compaction, their share of all evaluated
  prompt tokens (target: 10 % or less), prefill time;
* cost of eviction: KV and state bytes moved, waits;
* problem solving: solved of 8 per run, by task, solved per GPU-hour, solved per kWh; scoring missing is reported as
  missing; thermal share per run.

## Rule fixed in advance

A budget becomes a candidate default only if, in both runs, its solved per GPU-hour is not below cb12 of the same run
and its rebuild share is at most 10 %. Two runs of 8 tasks cannot establish a difference in solving ability (runs of
one condition differed by up to 3 tasks before); any difference is reported as an observation. The ladder tasks stay
unused. Structural changes (compaction that keeps the existing prefix intact) are considered only after this
measurement and are not part of it.
