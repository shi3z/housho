# Seat scheduler policies: simulation only

**Every number in this directory is SIMULATED** by `scripts/sched_sim.py` (a discrete-event model in Python, CPU
only). Nothing here was measured on the GPU and the scheduler source is unchanged. Measured values appear only in
the `measured` column of `validation.csv` and are copied from `results/native_cuda/vcm3_engine_run2/*.txt`.

    scripts/sched_sim.py validate     # -> validation.csv
    scripts/sched_sim.py compare      # -> policy_summary.csv (mean, min, max over 5 seeds), policy_runs.csv (per seed)
    scripts/sched_sim.py one --agents 256 --policy age_hard2x

## What is modelled

Workload of `tests/vcm3_engine_check.cpp`: N agents submit at once, 4 turns each, prompt 200 + (i % 7) * 13 tokens,
then 40..48 tool tokens + 1 re-evaluated token per later turn, 48..52 generated tokens per turn, no tool wait
(`test`). Second workload: 6 turns, tool wait 300..450 ms as in the `async_*` runs (`tool300`), and a heavy-tailed
variant (`toolheavy`: log-normal, median 300 ms, sigma 1.5, capped at 60 s).

Baseline = `Scheduler::rotate()` / `step()` / `finish()` as written: FIFO by `park_since`, seats held to the end of
the turn (the 64-token quantum is never reached by 48..52-token turns), and when the queue head has waited 60 s the
longest-running seated context is pushed out, parked with a new `park_since` (back of the queue), while the head is
seated two steps later and nobody else is seated meanwhile. States: 32 buffers, least recently used leaves when a
step needs a buffer.

Simplified: sequence-id fragmentation and `defragment()` relocations (and their state transfers) are not modelled;
KV pages are assumed to fit; `seats_blocking` (18 in the measured 256 run) never happens; all agents but the first
two of a wave arrive during the first step (fitted to the step counts of the `ref_*` runs).

## Calibration (from `vcm3_engine_run2` only)

- forward ms = thermal * (59.0 + 1.06 * decoding rows + 1.25 * prompt rows), from `ref_a256`, `kv_ref` and the
  first-token wait of a wave. One degree of freedom is left; `lowc` / `highc` in the CSV bracket it.
- thermal: the same row mix took 131.9 / 142.4 / 151.7 ms in `ref_a64` / `ref_a128` / `ref_a256` (GPU 57 -> 83 C).
  Factors 0.870 / 0.939 / 1.0; 0.911 for `seats_a64` is interpolated. **All policy tables use the 83 C model**, so
  the 64-agent rows are slower than the measured (cooler) 64-agent run.
- outside the forward pass: 1.3 ms per step + 0.313 ms per row with captured logits.
- **Unexplained residual**: the measured seats runs are slower than this model by ~0 (64), 0.9 (128) and
  **13.7 ms per step (256)**. The saved logs do not say why. Two brackets: `step` charges it per step (state
  transfers free), `xfer` charges it per simulated state transfer (12.3 ms at 256; 3.2 ms floor at 64 / 128).

## Validation of the baseline (simulated vs measured)

| run | tok/s | steps | decoding rows/step | parks | rotations | evictions | reloads | park wait total | park wait max | first-token wait max |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 187.8 / 191.9 (-2 %) | 451 / 457 | 27.8 / 27.5 | 224 / 224 | 0 / 0 | 224 / 223 | 192 / 205 (-6 %) | -0.4 % | 17.8 / 15.9 (**+12 %**) | 24.8 / 22.9 (+8 %) |
| 128 | 174.2 / 172.7 (+1 %) | 873 / 878 | 28.7 / 28.6 | 480 / 480 | 0 / 0 | 480 / 530 (-9 %) | 384 / 458 (**-16 %**) | -1 % | 55.1 / 50.0 (+10 %) | 58.9 / 54.2 (+9 %) |
| 256, no residual | 173.6 / 158.8 (**+9 %**) | 1759 / 1773 | 28.5 / 28.3 | 1096 / 1102 | 104 / 110 | 1092 / 1344 (**-19 %**) | 868 / 1126 (**-23 %**) | -9 % | 116.8 / 123.7 (-6 %) | 142.8 / 124.6 (**+15 %**) |
| 256, residual per step | 159.1 / 158.8 (fitted) | 1797 / 1773 | 27.9 / 28.3 | 1099 / 1102 | 107 / 110 | 1094 / 1344 | 870 / 1126 | -1 % | 122.2 / 123.7 (-1 %) | 155.6 / 124.6 (**+25 %**) |
| 64, tool 300 ms | 199.2 / 196.8 (+1 %) | 653 / 655 | 28.8 / 28.7 | 352 / 352 | 0 / 0 | 352 / 380 (-7 %) | 320 / 331 | -1 % | 18.9 / 16.1 (**+17 %**) | 26.6 / 22.9 (**+16 %**) |

Reference runs (no seats): tok/s, steps and step time within 1 %, first-token wait max within 6 %.

Reading: step counts, parks, rotations and total park wait are reproduced within 3 %. **Not reproduced within 15 %:**
state evictions / reloads at 128 and 256 (the missing ones are about the number of relocations, 79 and 231);
first-token wait max at 256 (4 simulated jobs of 1,024 are pushed out before their first token; the measured run
shows no such job); park wait max with a tool wait. The 256-agent tok/s is reproduced only with the fitted residual.
Therefore unreliable: absolute transfer counts, any gain in first-token wait max smaller than ~25 %, and the
throughput of every policy that moves more states (it depends on which residual bracket is true).

## Policies, 256 agents, `test` workload (SIMULATED; mean of 5 seeds; ranges are in the CSV)

tok/s is given for both brackets (`xfer` / `step`); the waits are from `xfer` and differ by < 4 % in `step`.

| policy | tok/s xfer / step | dec rows/step | evictions | park wait p50 / p95 / p99 / max (s) | first-token wait p50 / p95 / p99 / max (s) | turn time p95 / max (s) |
|---|---|---|---|---|---|---|
| baseline | 159.4 / 159.2 | 27.9 | 1092 | 53.9 / 104.8 / 113.9 / 119.4 | 54.4 / 107.9 / 117.2 / 154.4 | 155.0 / 176.6 |
| `nokick` (no 60 s rule) = `age_hard2x` | 163.9 / 163.1 | 29.7 | 992 | 54.3 / 106.5 / 116.3 / 121.3 | 54.7 / 107.1 / 116.6 / 121.7 | 116.1 / 129.3 |
| (1) `age` (order by job age, rest as baseline) | 151.2 / 148.6 | 24.4 | 1161 | 61.2 / 106.8 / 113.6 / 114.3 | 65.8 / 112.9 / 123.8 / 124.8 | 118.0 / 132.0 |
| (2) `tool` (+20 s for a returning agent) | 155.6 | 25.9 | 1072 | 60.6 / 109.1 / 122.6 / 122.8 | 64.0 / 114.9 / 131.8 / 139.7 | 120.0 / 144.7 |
| (2) `tool_only` (strict) | 155.8 / 147.9 | 23.7 | 580 | 2.6 / 248.3 / 293.9 / 305.4 | 3.8 / 242.4 / 297.0 / 308.4 | 249.3 / 314.6 |
| (3) `dynq` (swap-aware quantum, ~25 tokens) | 146.5 / 159.9 | 28.2 | 2279 | 30.2 / 59.2 / 63.3 / 66.3 | 31.2 / 108.3 / 122.6 / 126.6 | 147.4 / 189.1 |
| `q16` (fixed 16 tokens) | 131.9 / 161.5 | 29.0 | 3960 | 18.7 / 46.8 / 63.2 / 68.1 | 19.7 / 99.4 / 109.9 / 111.7 | 168.9 / 176.6 |
| (4) `res` (+30 s if state resident) | 149.9 | 24.0 | 1173 | 61.8 / 105.8 / 114.2 / 114.7 | 67.2 / 113.5 / 124.4 / 126.8 | 118.7 / 133.4 |
| (4) `res_only` (strict) | 158.3 / 150.6 | 24.3 | 526 | 6.0 / 169.8 / 175.0 / 178.9 | 5.0 / 172.4 / 178.8 / 187.5 | 178.1 / 193.3 |
| (5) `hard60` (60 s, any number per step) | 143.2 / 162.8 | 29.5 | 2801 | 0.6 / 98.7 / 116.1 / 127.3 | 65.2 / 114.7 / 123.4 / 128.3 | 125.5 / 138.1 |
| (5) `hard90` | 159.2 | 29.7 | 1362 | 54.1 / 105.7 / 116.1 / 124.0 | 54.8 / 111.2 / 119.3 / 124.9 | 121.7 / 134.5 |
| `age_tool_nokick` | 164.1 / 163.4 | 29.8 | 992 | 54.2 / 107.2 / 123.5 / 128.5 | 54.6 / 107.4 / 124.0 / 129.1 | 117.8 / 136.7 |
| `age_res_nokick` | 163.7 / 162.9 | 29.6 | 990 | 54.1 / 107.2 / 117.1 / 122.0 | 54.5 / 107.8 / 117.4 / 122.5 | 116.9 / 130.2 |
| `age_dynq` | 146.8 / 161.4 | 28.5 | 2286 | 5.0 / 103.0 / 118.0 / 131.8 | 60.6 / 114.3 / 130.4 / 135.5 | 126.6 / 147.1 |

64 / 128 agents and the tool-wait workloads: `policy_summary.csv`. In short: the 60 s rule never fires at 64 / 128,
so `nokick` / `age_hard2x` equal the baseline there; at 256 with tool waits they give +1.9 % tok/s and turn time
p95 145 -> 110 s; `dynq` at 128 gives park wait p95 47 -> 31 s, max 55 -> 42 s for -0.4 .. -2.3 % tok/s, but turn
time p95 60 -> 68 s.

## Findings

1. With turns that run to their end, park wait p95 / max at 256 agents is set by capacity (224 waiting / 32 seats
   x 15..17 s per turn), not by the order. No reordering (ageing, tool-return priority, resident-state preference)
   lowers p95 or max; the strict variants raise them by 50..160 %.
2. The 60 s forced rotation costs throughput at 256 and helps nobody in the model: once the whole queue has waited
   60 s it fires every third step, pushes out the context that is closest to finishing, sends it to the back of
   the queue and leaves seats empty for two steps.
3. Only time slicing shortens the individual park wait (p95 105 -> 59 s, max 119 -> 66 s), by splitting one long
   wait into several short ones: first-token wait p95 and turn time do not improve. Its throughput is between
   +0.4 % and -8 % depending on the unexplained residual.

## Recommendation (to put behind a switch, then measure)

**A. Adaptive maximum wait (`age_hard2x`).** Simulated at 256: tok/s +2.4 .. +2.8 %, turn time p95 155 -> 116 s,
park wait p95 / max unchanged (+1.6 %), no change at 64 / 128.
- queue order: by job submit time (a pushed-out context keeps its place), not by `park_since`;
- forced rotation only when the head has waited >= max(30 s, 2 x W), W = exponential mean of the park waits of the
  contexts seated so far (weight 0.05); never before the first context was seated from the queue;
- victim: the seated context with the most work left (prompt left + tokens left), never one with <= 8 tokens left,
  and only one that has generated >= 16 tokens since it was seated; the 64-token quantum stays as it is.

In these workloads the adaptive bound never fires, so the simulated gain is that of removing the 60 s rule
(`nokick` is identical); the victim rule is a safeguard for long prompts / long generations and is not exercised here.

**B. Only if the individual park wait is the target: swap-aware quantum (`dynq`).**
quantum_tokens = clamp(ceil(seats x swap_ms / (0.05 x smoothed step ms)), 8, 256), swap_ms = 6.4 (about 25 tokens
at 256); the pushed-out context and the queue head change places in the same `rotate()`, any number per step, the
step brings the state in. Do not use the current two-step incoming path for this: `q16_base` / `q24_base` (what
`--quantum 16` / `24` does today) lose 12 % tok/s in the model because seats stay empty.

## Limitations

- Calibrated on one run per configuration; GPU temperature changed step time by 15 % between those runs.
- The 256-agent residual (8 % of step time) is unexplained; B's cost cannot be decided without measuring it.
- Turn time is not in the saved logs, so its simulated improvement under A is not validated. A's gain in
  first-token wait max (154 -> 122 s) is inside the validation error and should not be counted.
- Per-agent timings are not saved (`*.agents` holds token counts and hashes only); only aggregates were validated.
- Closed workload with identical agents; the heavy-tailed tool wait is an assumption, not a trace.
