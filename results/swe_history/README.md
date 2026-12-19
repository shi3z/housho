# Software-development benchmark: runs on the OLD backend

Everything in this directory was produced with the llama.cpp-based backend **before** the
correctness fixes described in `reference/llama-backend/README.md`. Two of the three faults
found later were active in these runs (PLE n-gram history of every sequence but the first
in a batch; indexer keys of forked sequences). The numbers are kept as a record of that
backend and must not be compared directly with, or merged into, results of the native
engine.

| Run | What happened | Kept |
|---|---|---|
| 1 | Aborted at start: the context could not be created, `cudaMalloc failed: out of memory` while allocating the recurrent-state cache. | `run1_stderr.txt` |
| 2 | Stopped by hand after one stage (condition B, stage 1: 9/9 hidden tests, 18 turns). Only this one line was recorded; why it was stopped is not recorded. | `run2_results.jsonl` |
| 3 | Stopped after one stage: condition A, stage 1 ended with 0/9 because a turn hit the per-turn token limit. | `run3_results.jsonl` |
| 4 | Ran to the end (10,087 s wall clock), five conditions concurrently. | `run4_old_backend/` |

## Run 4

Hidden tests passed / total per stage (stages build on each other; a condition stops
advancing when it fails a stage):

| Condition | 1 | 2 | 3 | 4 | 5 | 6 | How it ended |
|---|---|---|---|---|---|---|---|
| A | 9/9 | 17/17 | 17/25 | – | – | – | stage 3: `prompt and max_tokens exceed the per-sequence context` |
| B | 9/9 | 9/17 | 9/25 | 9/33 | 9/43 | 9/52 | turn limit (60) from stage 3 on |
| C | 9/9 | 16/17 | 16/25 | 16/33 | 16/43 | 16/52 | turn limit from stage 3 on |
| D | 9/9 | 17/17 | 25/25 | 25/33 | 25/43 | 25/52 | turn limit from stage 3 on |
| E | 3/9 | 4/17 | 4/25 | 4/33 | 4/43 | 4/52 | turn limit in every stage |

Whole run: 554,140 generated tokens, 54.9 generated tok/s over wall-clock time (57.8 over
GPU-busy time), peak VRAM 79,732 MiB, GPU at most 86 C and throttled in 99.8 % of the
samples, 0 context forks.

What these numbers do and do not show:

* The conditions are defined in `benchmarks/bench_swe.cpp`.
* Failures by turn limit are failures; the limit was not raised.
* Because the PLE fault corrupted every sequence but the first of each decode batch, and
  five conditions shared the batches, the quality of four of the five conditions at any
  time was degraded by the backend. Which condition was the unaffected one varied from
  step to step. No conclusion about the conditions relative to each other should be drawn
  from this run.
* The throughput is that of a throttled GPU running a faulty backend with five agents;
  it is not a baseline for the native engine's targets.
