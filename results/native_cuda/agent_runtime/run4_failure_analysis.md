# test_agent_native run 4: one failed check of 29, and what it was

`[FAIL] no polling: the lead needed 7 turns` (limit: 6). Run 3 of the same test passed with 6 turns.

## What differed

The archived transcripts of run 3 and run 4 (`segments.log` of both test directories) were compared line by line.

* Every model output is identical in both runs up to the lead's last turn: the three `fork` calls, the three
  `yield` calls, each worker's turns and reports, the lead's three `read_file` calls. Workers generated 927
  tokens in both runs; forks inherited 9,993 context tokens in both; 6 system calls in both.
* The lead's *prompt* differed in two places, both written by the runtime, not by the model:
  the wall-clock seconds in the result line (`[task sum: done, agent 11, 12 s, ...]` vs `13 s`; `14 s` vs
  `15 s`; `19 s` vs `20 s`) and memory addresses in the timeline line (`#434 .. #464` vs `#433 .. #464`), which
  depend on how the threads of concurrent workers interleave their writes.
* After that, the lead in run 4 made one more ordinary call (`list_dir board`) before its final answer. That is
  the seventh turn. It is not polling: the number of waiting calls (`yield`) is three in both runs, one per result.

## Classification

| Suspect | Finding |
|---|---|
| Inference state, KV sharing, recurrent state | Not involved: identical outputs for identical inputs throughout; fork accounting identical |
| Context compaction | Not involved: 0 compactions in this test case |
| Scheduler | Not involved in correctness; it only decides the order in which workers finish |
| Tool execution (the refactored file tools) | Not involved: tool results are identical in both runs |
| Runtime prompt text | **Cause**: elapsed seconds were shown to the model, so greedy runs were not reproducible |
| Test | **Cause**: the check counted turns, which is not what "no polling" means |

## Changes

* The result line no longer contains wall-clock time (it stays in the metrics).
* The check now counts waiting calls: `syscalls - forks <= tasks`. Turns are printed, not checked.

Memory addresses in the timeline line still depend on thread interleaving; runs with several concurrent
agents are therefore not bit-reproducible end to end, single-agent runs are.

Relevance to Terminal-Bench: none for correctness. Single-agent conditions are unaffected; the elapsed-time text
only appeared in results of worker tasks.
