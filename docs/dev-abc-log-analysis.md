# Condition C under the microscope: discarded tokens, compactions, and why speed did not follow

Log analysis only (no GPU), of the development comparison in [dev-abc-comparison.md](dev-abc-comparison.md).
Tool: `scripts/session_timeline_analysis.py <job dir>`; output per condition in
`results/dev_comparison/abc_20261220/{A,B,C}/timeline_analysis.{json,md}`.

Sources and their limits: the runtime's counters per task are exact. The saved timeline holds every answer, tool
call and result with its time, but not the deliberation, and **the runtime does not log a compaction as an
event**. Per-event values below are therefore reconstructions and are marked "estimated"; totals are exact.

## 1. Where the 32,027 discarded tokens of C went

The runtime counts tokens as discarded on five paths only: a turn cut by the output limit without a complete tool
call, the turn in progress when the budget ends, a repeated identical call, a turn replaced by a thought fork, and
a cancelled turn. Closing an over-long deliberation, a compaction and a stall rebuild discard nothing.

| Cause | Tokens in C | Share | A | B |
|---|---|---|---|---|
| Output limit: a tool call (a long file being written) cut at the turn limit, not executed | 26,150 (5 turns, estimated split) | 82 % | 11,204 (2 turns) | 14,565 (3 turns) |
| Other: the turn in progress when the 45 minutes ended (8 tasks) | 5,877 (estimated split) | 18 % | 8,636 | 5,796 |
| Thinking budget exceeded | 0 | | 0 | 0 |
| Context compaction | 0 | | 0 | 0 |
| Stall rebuild | 0 | | 0 | 0 |
| Tool call syntax errors (unknown tool, missing parameter) | 0 (no such call in any timeline) | | 0 | 0 |
| Repeated identical calls | 0 | | 0 | 0 |
| Total (exact) | 32,027 | | 19,840 | 20,361 |

The five cut-off turns of C (time in the task, length of the turn, estimated size):

| Task | At | Turn | Tokens (est.) |
|---|---|---|---|
| bun-sourcemap-leak | 1,139 s | 503 s | 6,658 |
| bun-sourcemap-leak | 2,032 s | 336 s | 4,443 |
| ks-solver-cpp | 1,436 s | 516 s | 6,834 |
| vf2-speedup-networkx | 1,689 s | 321 s | 4,109 |
| wdm-design | 2,462 s | 310 s | 4,106 |

All five are the same event: the agent writes a whole source file in one `write_file` call and the call is still
open when the turn reaches its 4,000-token limit; the runtime does not execute a truncated call and tells the
agent to write in parts. Turns of about 6,700 tokens are a deliberation closed by the runtime at 3,000 followed
by an answer cut at the limit. The thinking budget is therefore not a discarding path of its own, but it is half
of the cost of the two largest events.

C lost more this way than A and B (5 turns against 2 and 3). C is also the condition in which most tasks got as
far as writing code (7 of 8, against 5 and 6), so more long writes were attempted; with one run per condition
this cannot be separated from chance. The loss is not an effect of the context configuration.

Each cut-off turn cost its agent 5 to 9 minutes of its 45. An output limit that extends a file write in place
exists in the adaptive modes (`answer_budget_max`) and is part of the registered DYN condition; in the fixed-budget
conditions the 4,000-token turn limit stays as it is.

## 2. The eight compactions of C

| Task | Compactions | Trigger | Prompt tokens evaluated again | Reused from the prefix snapshot | Rebuild time | Re-reads of a lost file afterwards |
|---|---|---|---|---|---|---|
| layout-config-recreation | 3 | 2 stall rebuilds, 1 full context | 49,030 | 8,461 | 79.0 s | 2 |
| pretrain-shard-corruption | 2 | 2 stall rebuilds | 30,484 | 5,431 | 47.6 s | 1 |
| gsea-proteomics | 2 | 1 stall rebuild, 1 full context | 28,454 | 4,304 | 43.6 s | 0 |
| vf2-speedup-networkx | 1 | 1 stall rebuild | 6,653 | 2,152 | 10.1 s | 0 |
| other four tasks | 0 | | 0 | 0 | 0 | 0 |
| All | 8 | 6 stall, 2 full context | 114,621 | 20,348 | 180 s | 3 |

Counts, tokens and times are exact per task; they are not recorded per event.

**Six of the eight were not caused by a full context.** The stall rule rebuilds a context after 12 turns without a
file change or a test result. Replaying the timelines finds exactly six such points, in the same tasks as the
runtime's stall counter:

| Task | Turn | At | Answers and tool output in the context since the last rebuild (estimated; deliberation not included) |
|---|---|---|---|
| gsea-proteomics | 12 | 157 s | about 5,100 tokens |
| layout-config-recreation | 12 | 242 s | about 11,700 tokens |
| pretrain-shard-corruption | 12 | 386 s | about 10,800 tokens |
| vf2-speedup-networkx | 12 | 790 s | about 18,400 tokens |
| pretrain-shard-corruption | 24 | 1,437 s | about 10,400 tokens |
| layout-config-recreation | 40 | 2,535 s | about 62,000 tokens |

Four of them fall on turn 12: the agents were still exploring (reading files, running analysis commands) and
had not written a file or run a test in their first twelve turns. Contexts of 5,000 to 18,000 tokens, far below
the 60,000 budget, were rebuilt and evaluated again. That is recomputation the long context was supposed to
remove, caused by a rule that treats exploration as a stall.

The two full-context compactions (one each in `layout-config-recreation` and `gsea-proteomics`) happened at the
60,000 budget by definition of the trigger; their individual sizes are not recorded.

**What was lost.** A rebuild keeps the request, the activity log, the working notes, file pages and recent
turns, and drops the text of earlier turns, including all deliberation. Visible consequences: three re-reads of
an unchanged file that had been dropped (two tasks). No agent used the memory tools after a rebuild in C (0
memory calls in all eight tasks; A had 59), so nothing dropped was looked up again. Whether dropped deliberation
was needed cannot be seen in these logs.

## 3. Why effective speed was the same in B and C although recomputation fell

Scheduler counters (exact):

| | A | B | C |
|---|---|---|---|
| GPU busy time | 2,749 s | 2,696 s | 2,695 s |
| Steps | 33,192 | 34,333 | 35,797 |
| Mean step | 82.5 ms | 78.3 ms | 75.2 ms |
| Generated tokens per step | 7.65 | 7.89 | 7.89 |
| Prompt tokens per step | 17.1 | 12.5 | 8.0 |
| Generated tokens | 253,738 | 270,712 | 282,229 |
| Discarded | 19,840 | 20,361 | 32,027 |
| Kept | 233,898 | 250,351 | 250,202 |

* **Nearly every step is a decode step for the eight agents, and prompt tokens ride along in it.** Between
  conditions the step got 3 to 4 ms shorter for every 4.5 prompt tokens fewer: about 0.7 to 0.9 ms per prompt
  token. At that rate prompt evaluation took about 17 % of GPU time in A, 12 % in B and 8.5 % in C; the rest,
  about 69 ms per step, is the cost of decoding one token for eight contexts and does not depend on how many
  prompt tokens were avoided.
* So the 141,000 prompt tokens C saved over B are worth about 110 s of GPU time, 4 % of the run: 4.3 % more
  steps and 4.3 % more generated tokens (270,712 -> 282,229). Even with no recomputation at all C would gain
  at most about another 9 %.
* **The 4 % was then lost to cut-off file writes**: C discarded 11,666 tokens more than B, almost exactly the
  11,517 it generated more. Kept tokens: 250,351 and 250,202.
* From the agent's side: model time is 98 % of the 45 minutes in both (tools take 197 s of 21,600 agent-seconds
  in C); time inside rebuilds was 410 agent-seconds in B and 180 in C, 1.9 % and 0.8 %.

In the synthetic 17-agent load ([mixed-load.md](mixed-load.md)) halving the rebuild doubled generation because
six prompt tokens were evaluated per generated token there. On these tasks the ratio was 2.2 (A), 1.6 (B) and
1.0 (C): the thrashing regime of the load test is not where eight real agents with a 28,000-token budget are.
The limit here is the decode step: about 115 tokens per second for eight agents at the throttled clock
(1,266 MHz), 12 to 13 per agent.

## 4. What each mechanism did in C, separately

| Mechanism | Active in C | What the logs show |
|---|---|---|
| Long context (60,000) | yes | full-context compactions 43 (A) -> 14 (B) -> 2 (C) |
| Stall rebuild (unchanged rule, all conditions) | yes | 12 -> 9 -> 6 rebuilds; in C they are 6 of the 8 compactions and most of the remaining recomputation |
| Low-water rebuild (to half the budget) | yes | not separable: C differs from B in budget and in this at once; no condition has one without the other |
| Reusable prefix | yes | 20,348 prompt tokens served from the snapshot at rebuilds (15 % of what rebuilds needed); in A and B the ordinary system-prefix snapshot served 118,360 and 49,496 over more rebuilds |
| Dropping deliberation from the context | no (not enabled in any of A, B, C) | nothing to report |
| Host tier (evict and restore) | enabled, never triggered | 0 evictions, 0 restores, 0 bytes: no effect in this run |

## What follows (no change is made while the registered runs are in progress)

1. The stall rule should not rebuild a context that is far below its budget; a notice without a rebuild would
   keep the prompt. To be changed and measured after the registered comparisons.
2. Long file writes cut at the turn limit were the largest waste in all three conditions (56 to 82 % of the
   discarded tokens). The registered DYN and AIR conditions extend an answer in place; whether that removes the
   loss will be visible in their `cutoffs` and `tok_discard`.
3. Compactions should be logged as events (trigger, length before, tokens evaluated and reused), so that this
   section does not have to be reconstructed.
4. On these tasks, further reduction of recomputation is worth at most about 9 % of generation. The larger levers
   are what the tokens are spent on (67 to 76 % deliberation) and the decode step itself.
