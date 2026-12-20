# Development comparison A / B / C: context handling

Eight Terminal-Bench 4.1 development tasks at once, single agent per task (mode D), 2,700 s and 120,000 generated
tokens per task, same engine settings (1,024 tokens per step, expert groups of 16, 12 GiB positional pool), run
back to back on 2026-12-20. Raw: `results/dev_comparison/abc_20261220/` (`comparison.csv`, per condition
`summary.json`, `trials.csv`, `failure_analysis.csv`, `telemetry_summary.json`, `command.txt`).

**All three conditions solved 0 of 8; every task ended at the time budget.** With that result this is a
measurement of runtime efficiency, not of intelligence, and it is not an official score (the official limit of
these tasks is 8 hours, and these 8 tasks are development tasks).

![Prompt tokens by kind](figures/dev_abc_prefill_by_kind.png)

| Quantity | A conventional (budget 12,000) | B long context (28,000) | C long context (60,000), low-water rebuild, reusable prefix, host tier on |
|---|---|---|---|
| Solved | 0 / 8 | 0 / 8 | 0 / 8 |
| Ended by | time budget (8) | time budget (8) | time budget (8) |
| Wall time per task (s) | 2,700 | 2,700 | 2,700 |
| Generated tokens, all tasks | 253,738 | 270,712 | 282,229 |
| Generated tok/s (wall) | 90.3 | 97.7 | 102.0 |
| Effective tok/s (discarded turns removed) | 83.2 | 90.4 | 90.5 |
| Turns | 258 | 284 | 268 |
| Prompt tokens evaluated | 568,294 | 427,628 | 286,430 |
| of these evaluated again after a compaction | 378,914 (66.7 %) | 254,565 (59.5 %) | 114,621 (40.0 %) |
| Compactions | 55 | 23 | 8 |
| Seconds spent in rebuilds, all tasks | 601 | 409 | 181 |
| Sequences evicted to host / restored | 0 / 0 | 0 / 0 | 0 / 0 |
| Waits for memory | 0 | 0 | 0 |
| VRAM, process maximum (MiB) | 77,546 | 77,546 | 77,578 |
| GPU while busy | 83.3 °C, 1,272 MHz | 83.6 °C, 1,267 MHz | 83.6 °C, 1,266 MHz |
| Tasks in which a source file was written | 5 | 6 | 7 |
| Mean share of tokens in deliberation | 0.76 | 0.72 | 0.67 |
| Stall notices | 12 | 9 | 6 |

## What the run supports

* **Keeping context reduces recomputation**: prompt tokens evaluated again fell from 378,914 to 114,621 (-70 %)
  and the share from 67 % to 40 %. The provisional goal of 10 % was not reached: six of the eight compactions left in C
  come from the stall rule (a context is rebuilt after 12 turns without progress) and two from a full context
  ([log analysis](dev-abc-log-analysis.md)).
* **Generation speed moved little**: +13 % generated tok/s from A to C, and effective tok/s is the same in B and
  C (90.4, 90.5) because C discarded more tokens (32,027 against 20,361). The GPU clock was the same in all three
  (within 0.5 %), so the differences are not thermal.
* **The host tier did nothing here**: with eight contexts the GPU pool was never short, nothing was evicted or
  restored. C's reduction is the effect of the longer context and the rebuild policy only. State restore is
  measured separately (single context: [virtual-context-memory.md](virtual-context-memory.md); several long
  contexts: pending).
* **No effect on solving is shown.** 0 of 8 in every condition. The behaviour columns (more tasks with code
  written, fewer stall notices) point the same way as the efficiency numbers but are single runs of eight tasks
  and are not evidence of more problem solving.

Status of the techniques after this run:

| Technique | Implemented | Run on real tasks | Effect confirmed |
|---|---|---|---|
| Long context (28,000 / 60,000) | yes | yes | recomputation -33 % / -70 %; no change in solved tasks |
| Low-water rebuild + reusable prefix | yes | yes, only together with the 60,000 budget | not separable in this run |
| Host tier for attention pages | yes | yes, but never triggered | none measured on tasks |
| Dropping deliberation from context | yes | no (functional check only) | not measured |
