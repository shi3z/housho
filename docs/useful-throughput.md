# Useful throughput: why 416.8 tok/s became 47.6 tok/s on real tasks

416.8 generated tok/s is the engine's sustained rate with 128 synthetic agents that always have something to
generate. Terminal-Bench smoke run 1 averaged 47.6 tok/s while busy. The server's counters over that run
(`results/official_benchmarks/terminal_bench/tb41_smoke_D_n5_k1/summary.json`) say where the difference is.

| Quantity | Smoke run 1 (5 tasks) | Synthetic 128-agent run |
|---|---|---|
| Mean active batch (decoding contexts per step, time-weighted) | **2.43** | about 128 |
| Time per scheduler step | 55.6 ms | – |
| Generated tok/s, wall | 42.3 | 416.8 |
| Effective tok/s (not discarded), wall | **21.4** | – |
| Discarded share of generated tokens | 49.3 % | 0 |
| Prompt tokens evaluated per generated token | 1.97 | below 0.1 |
| GPU idle share | 3.5 % | 0 |
| Time the agents waited for tools (sum) | 18 s of 8,054 s of model time | – |
| Solved tasks per GPU-hour | 0 | – |

Reading:

1. **The batch was nearly empty.** A step costs tens of milliseconds whether it carries 2 or 128 sequences; with
   2.43 sequences per step the GPU was "busy" 96.5 % of the time and still produced a tenth of what it can. The
   GPU was not waiting for tools (18 s in total): there were simply too few agents. Five concurrent tasks cannot
   fill this engine. The lever is the number of contexts that are ready at the same time: more tasks at once,
   and branches of a thought fork, in one scheduler.
2. **Half of what was generated was thrown away** (the output-limit defect of that run, since fixed by not
   discarding the turn).
3. **Two prompt tokens were evaluated for every generated token.** Each compaction rebuilds the context from
   text and evaluates it again; only the system prefix is reused. Prefill shares the step with decoding and
   lengthens it. Rebuilding less (keeping the attention pages and the recurrent state of the unchanged prefix)
   is the engine-side item behind this number.
4. **Thermal throttling** (93 % of the busy time at 84 °C, clock about 7 % down) matters least of the four.

The measures are now part of every job summary (`scripts/summarize_harbor_job.py`): total and effective tok/s,
discarded share, re-read tokens (estimated from the size of tool results that brought back unchanged files),
GPU idle share, tool wait, mean active batch, solved tasks per GPU-hour, generated tokens per solved task.

What is done about it so far: the baseline runs twelve tasks at once (two conditions, six each) on one server
instead of five; turns are no longer discarded at the output limit. Not done: admission of more tasks up to the
memory limit as the default, reuse of attention pages across compaction.

## Addendum: the shared server under 17 sessions (baseline, 2026-12-20)

A second look, with the baseline running (two conditions, six tasks each, plus the five sessions of smoke run 2
on one server; raw sample in `results/official_benchmarks/terminal_bench/shared_server_sample_20261220.json`),
corrects the first reading. Over 120 s:

| Quantity | Value |
|---|---|
| Generated tokens per second | 49.1 |
| Prompt tokens evaluated per second | 298.9 |
| Rows (prompt + generated) per second | 348.1 |
| Time per step | 331 ms |
| Prompt rows per step | 99.1 |
| Decoding contexts per step (time-weighted) | 8.69 |
| Sessions that neither generated a token nor ran a command | 11 of 17 |
| GPU | 84 °C, thermally throttled, clock 1,080 MHz (nominal 1,410) |

* The engine was not short of work: it evaluated about 350 rows per second, close to what it does in the
  416.8 tok/s measurement. **86 % of those rows were prompt tokens.** The useful rate is low because of what the
  rows are, not because the batch is empty. With more sessions the earlier "empty batch" picture turned into
  this one.
* A step with about 100 prompt rows takes 331 ms, and every decoding context gets one token per step: under
  prefill load each agent generates about 3 tokens per second.
* Prompt room is divided equally among all waiting contexts, so a 12,000–24,000 token rebuild advances by a few
  rows per step and takes many minutes; one session had made no progress for 17 minutes. Nothing starves for
  ever, but everything is slow at once.

Consequences drawn (implemented, **not run**: the GPU is occupied by the baseline, whose configuration and
server stay as they are):

* fewer prompt tokens in the first place: `strip_thinking`, `compact_target`, `stable_prefix`
  ([prefill-amplification.md](prefill-amplification.md));
* `--prefill-policy 1`: shortest remaining prompt first with an age limit, instead of equal shares, so that
  prompts finish one after another and contexts return to generating sooner. Whether long runs are also cheaper
  per row in mixed steps, as they are in pure prefill (746 tok/s), has to be measured.

At the measured rate the two baseline conditions will take days, not hours.
