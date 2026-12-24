# Seat count and seats during tool waits: VRAM plan and trace-driven simulation

2026-12-24. CPU only. **Every throughput, wait and transfer figure below is SIMULATED** by `scripts/seat_plan.py`
(`plan | classes | validate | grid | policy | test`) unless marked measured; section 1 is arithmetic on measured
sizes. Nothing ran on the GPU, no source file was changed. Outputs: `results/native_cuda/seat_plan/`.

## Summary

1. **VRAM**: a seat costs 58.6 MiB = 12,500 KV positions; 16 -> 64 seats moves the KV pool from 12.9 to 10.2 GiB.
   Seats are cheap; what limits 64 seats is 40k-token contexts (only 58 seated contexts fit).
2. **Throughput is almost flat in the seat count on real agent traces**: 95 / 109 / 115 / 117 tok/s with 16 / 32 /
   48 / 64 seats at 256 agents (3.5 prompt tokens per generated token: prompt rows dominate). The +5 % / +7 % of 48 /
   64 seats exists only if a decoding row above 32 costs the same 1.79 ms; at twice that (assumption) they are
   0.4 % / 1.2 % **slower** than 32. More seats shorten waits in both cases.
3. **Tool waits**: today the seat is given up at the end of every turn, so no seat is idle because of a tool call:
   already work-conserving. Keeping the seat changes tok/s by 0 .. +1.4 % and completion time by -0.2 .. +1.8 %
   (inside the validation error); it changes *who* waits: first-token wait p50 199 -> 2.3 .. 3.8 s (256 agents,
   32 seats) for seat wait p95 +6 .. +13 %. Not work-conserving today (simulated): seats are empty 3.8 % of seat
   time because a context that was given a place waits up to 2 s for a free state buffer (`seats_blocking`).

## 1. VRAM plan (arithmetic)

Inputs: weights 61.9 GiB, workspace 1.5 GiB, state 58.6 MiB per seat, KV 4.8 KiB per position, step graphs 14.5 MiB
x 64, other process 0.4 GiB, device 80 GiB. Measured: 48 seats + 12 GiB pool = 79.0 GiB process (0.6 GiB under the
79.6 GiB left by the other process). 79.0 - 61.9 - 1.5 - 2.75 - 12 = **0.85 GiB is not explained** by the listed
items; it is kept as fixed overhead.

    pool(n)        = 79.0 - 64.25 - n x 0.05723 GiB     (64.25 = weights + workspace + unexplained); positions = pool / 4.8 KiB
    pool_graphs(n) = pool(n) - 64 x 14.5 MiB (0.906)    ASSUMES the measured point had no graph cache (else read "no graphs" as "with")
    KV need(N, L)  = (N x (L - 2152) + 2152) x 4.8 KiB  shared prefix counted once
    host share     = max(0, 1 - positions / (N x (L - 2152) + 2152));  host RAM = host share x KV need + (N - n) x 58.6 MiB

| seats | states GiB | pool GiB, no graphs | positions | pool GiB, graphs | positions | seated contexts that fit, 12k / 24k / 40k |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 0.92 | 13.83 | 3,021,482 | 12.93 | 2,823,509 | 286 / 129 / 74 |
| 24 | 1.37 | 13.37 | 2,921,472 | 12.47 | 2,723,498 | 276 / 124 / 71 |
| 32 | 1.83 | 12.92 | 2,821,461 | 12.01 | 2,623,488 | 266 / 120 / 69 |
| 48 | 2.75 | 12.00 | 2,621,440 | 11.09 | 2,423,466 | 246 / 110 / 64 |
| 64 | 3.66 | 11.08 | 2,421,418 | 10.18 | 2,223,445 | 225 / 101 / **58** |

Share of KV on the host tier / host RAM for KV + evicted states in GiB (pool with graphs):

| seats | 64 agents: 12k, 24k, 40k | 128 agents: 12k, 24k, 40k | 256 agents: 12k, 24k, 40k |
|---:|---|---|---|
| 16 | 0 % / 2.8, 0 % / 2.8, 0 % / 2.8 | 0 % / 6.4, 0 % / 6.4, 42 % / 15.7 | 0 % / 13.7, 50 % / 26.4, 71 % / 45.2 |
| 24 | 0 % / 2.3, 0 % / 2.3, 0 % / 2.3 | 0 % / 6.0, 3 % / 6.3, 44 % / 15.7 | 0 % / 13.3, 51 % / 26.4, 72 % / 45.2 |
| 32 | 0 % / 1.8, 0 % / 1.8, 0 % / 1.8 | 0 % / 5.5, 6 % / 6.3, 46 % / 15.7 | 0 % / 12.8, 53 % / 26.4, 73 % / 45.2 |
| 48 | 0 % / 0.9, 0 % / 0.9, 0 % / 0.9 | 0 % / 4.6, 13 % / 6.3, 50 % / 15.7 | 4 % / 12.4, 57 % / 26.4, 75 % / 45.2 |
| 64 | 0 % / 0, 0 % / 0, 8 % / 0.9 | 0 % / 3.7, 21 % / 6.3, 54 % / 15.7 | 12 % / 12.4, 60 % / 26.4, 77 % / 45.2 |

Host RAM does not depend on the seat count once anything spills. 64 and 128 agents need at most 16 GiB. 256 agents
at 40k need 45 GiB (59 GiB if the host tier ever holds every page and state), which leaves 66 to 80 GB of the 125 GB
for 256 containers, OS and page cache (~0.25 GiB per container): **not safe without a per-container memory figure**,
which this analysis does not have. 256 agents at 24k (26 GiB) is the comfortable limit.

## 2. Simulator and its validation

Model: steps, the prompt budget (256 rows while anybody decodes, `n_batch` 1024), `rotate()` (FIFO by
`park_since`, 64-token quantum, 60 s rule, one pushed-out context per `rotate()`, its successor seated two steps
later and nobody else meanwhile, 2 s limit when no state buffer is free), `finish()`, lazy LRU state eviction,
prefetch at submit, KV pool with LRU eviction of whole contexts outside the step; rotation code copied from
`scripts/sched_sim.py` (branch `vcm2`). Step ms = 37.3 + 1.79 x decoding rows + c x prompt rows. Charged to the step
(pessimistic: the engine overlaps them): 3.3 ms per state transfer; KV bytes at 17.3 GiB/s both ways (**assumption**:
the state swap's rate, 58.6 MiB in 3.3 ms; an older measurement of KV pages going out is 4.4 GiB/s).

**Real run** (27 sessions of `load_default_p32`, no seats, 48 buffers; measured values from the trace's reference):

| metric | measured | c = 1.5 | **c = 1.7** | c = 1.9 |
|---|---:|---:|---:|---:|
| steps | 23,278 | +1.3 % | **+1.1 %** | +1.0 % |
| ms per step | 130.4 | -7.6 % | **-1.1 %** | +5.4 % |
| sessions per step, time-weighted (the 15.6) | 15.63 | +6.6 % | **+7.7 %** (16.83) | +8.5 % |
| decoding rows per decode step | 11.87 | -1.6 % | **-1.4 %** (11.70) | -1.3 % |
| tok/s over the wall (81.3; simulated wall + the measured 359 s without steps) | 81.31 | +5.7 % | **-0.3 %** | -5.6 % |

Honest reading: c is the one free parameter and 1.7 is what this very run implies (130.4 = 37.3 + 1.79 x 11.9 +
c x 42), so the agreement at c = 1.7 is partly by construction; over the stated range of c the error is **+-6 to
7 %**. Independent of c: steps +1 %, decoding rows -1.4 %, sessions per step +7.7 %. The run was throttled (83.5 C).

**Synthetic 256 agents / 32 seats** (engine-level load, old kernels: step model of `sched_sim.py`), measured ->
SIMULATED: decoding rows per step 28.4 -> 28.40; steps 1,773 -> 1,767; parks 1,102 -> 1,107; rotations 112 -> 115
(+2.7 %); steps blocked 2 s on a state buffer 18 -> 16; state evictions 1,341 -> 1,107 (**-17 %**), reloads 1,126
-> 883 (**-22 %**); max park wait 135 -> 117.5 s (**-13 %**); tok/s 158.8 -> 169.1 (**+6.5 %**, the 13.7 ms per
step `sched_sim` could not explain either). Therefore: transfer counts and GiB moved are **low by about 20 %**
(`defragment()` relocations are not modelled), and tok/s differences below ~7 % between two rows are not established.

## 3. Seats x agents, today's policy (SIMULATED)

The 27 sessions repeated to 64 / 128 / 256 agents (copies 7 s apart), every session runs all its turns
(640k / 1.28M / 2.61M generated tokens, 3.5 prompt tokens each). KV pool as in section 1 with graphs. `lin`: rows
above 32 cost 1.79 ms; `pess`: 3.58 ms (**both are assumptions, nothing above 32 rows is measured**).

| agents | seats | tok/s lin (pess) | prompt tok/s | decoding rows: mean, p10 / p50 / p90 | ms per step | state GiB moved | seat wait p50 / p95 / max s | first token p50 / p95 s | completion p50 / p95 s |
|---:|---:|---|---:|---|---:|---:|---|---|---|
| 64 | 16 | 95.1 | 336 | 13.9, 12 / 15 / 16 | 147 | 441 | 62 / 301 / 866 | 44 / 70 | 4,574 / 6,658 |
| 64 | 24 | 100.5 | 355 | 17.8, 11 / 20 / 23 | 177 | 405 | 46 / 229 / 685 | 34 / 62 | 4,216 / 6,241 |
| 64 | 32 | 103.7 | 366 | 20.7, 8 / 19 / 31 | 200 | 381 | 35 / 166 / 565 | 27 / 55 | 4,027 / 6,049 |
| 64 | 48 | 108.2 (104.2) | 382 | 26.1, 12 / 16 / 47 | 242 | 234 | 0.6 / 75 / 261 | 11 / 46 | 3,838 / 5,856 |
| 64 | 64 | 109.3 (104.2) | 386 | 27.6, 11 / 16 / 56 | 253 | 0 | 0.3 / 0.5 / 0.6 | 2.7 / 61 | 3,819 / 5,791 |
| 128 | 16 | 94.6 | 335 | 13.9, 13 / 14 / 15 | 147 | 1,222 | 146 / 724 / 2,432 | 109 / 163 | 9,281 / 13,707 |
| 128 | 24 | 103.1 | 365 | 20.3, 17 / 22 / 23 | 198 | 1,193 | 123 / 600 / 2,015 | 90 / 141 | 8,452 / 12,506 |
| 128 | 32 | 108.4 | 384 | 27.3, 22 / 30 / 31 | 252 | 1,148 | 107 / 532 / 1,654 | 84 / 140 | 8,069 / 11,944 |
| 128 | 48 | 112.4 (108.4) | 398 | 35.5, 17 / 39 / 47 | 317 | 722 | 87 / 388 / 1,300 | 67 / 130 | 7,690 / 11,490 |
| 128 | 64 | 114.2 (107.5) | 405 | 40.8, 15 / 39 / 62 | 358 | 685 | 62 / 296 / 877 | 54 / 135 | 7,571 / 11,328 |
| 256 | 16 | 95.2 | 336 | 14.0, 13 / 14 / 15 | 148 | 2,427 | 331 / 1,536 / 5,233 | 237 / 331 | 18,585 / 27,123 |
| 256 | 24 | 104.3 | 368 | 21.3, 19 / 22 / 23 | 205 | 2,354 | 278 / 1,338 / 4,641 | 212 / 286 | 17,037 / 24,758 |
| 256 | 32 | 109.2 | 386 | 28.3, 25 / 30 / 31 | 260 | 2,243 | 254 / 1,259 / 4,432 | 199 / 288 | 16,237 / 23,619 |
| 256 | 48 | 114.6 (108.8) | 404 | 41.6, 34 / 45 / 47 | 364 | 2,055 | 228 / 1,027 / 3,742 | 185 / 297 | 15,370 / 22,573 |
| 256 | 64 | 117.0 (107.9) | 413 | 51.9, 34 / 57 / 62 | 445 | 1,885 | 209 / 916 / 2,993 | 174 / 286 | 14,929 / 22,084 |

GPU busy share >= 0.997 in every cell. Row histograms: `rows_hist.csv`. State transfers take 0.4 to 0.5 % of the
time (129 s of 23,855 s at 256 / 32): the swap cost is not what limits.

**KV moved**: 0 GiB in every cell above: live contexts average 11.3k tokens and 256 of them need 2.34 M positions,
which fit. What-if with the KV bytes per position scaled (compute unchanged), 32 / 48 seats: contexts ~23k (x2):
128 agents 0 GiB; 256 agents 1,612 / 1,480 GiB, tok/s -0.4 %. Contexts ~37k (x3.3): 128 agents 919 / 1,124 GiB,
-0.7 / -0.4 %; 256 agents 4,252 / 4,152 GiB, -1.0 / -1.2 % (another -1.5 % at 4.4 GiB/s outbound, if not
overlapped). KV restore is a 1 to 3 % matter under these assumptions, not a reason to choose a seat count.

## 4. What happens to a seat during a tool call (policies SIMULATED)

Today (`Scheduler::finish()`): the seat is free the moment the turn ends and the next `rotate()` gives it to the
head of the queue; the agent's next turn is a new job behind everybody already parked, even after a 70 ms tool
call. The recurrent state stays in its buffer until a step needs the buffer (LRU: **lazy, the default, already in
the engine**, `QwenGpu::acquire_buf`); with `SchedConfig::state_evict_idle` it leaves at once when others are
parked and no buffer is free ("idle"). So (b) is today's seat rule with unconditional eager eviction.

Policies: (a) keep the seat through every tool wait (given up only to a head that waited 60 s); (b) release, state
to host at once; (c) release when a runnable agent waits for a seat and the predicted remaining wait exceeds a
threshold, state leaves at once; (d) = (c), lazy. A kept seat continues the next turn without queueing; the 64-token
quantum still applies. Predictor: command class known at issue time: median remaining duration given class and
time already waited, from the 4,152 calls of the *other* load jobs; `sleep N` uses N. 256 agents, 32 seats:

| policy | tok/s | rows | swaps per 1,000 tokens | seat idle % (tool) | seats empty % | seat wait p50 / p95 / max s | first token p50 / p95 s | completion p50 / p95 s | releases / of them back within 100 ms |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| today (lazy) | 109.2 | 28.3 | 15.0 | 0 | 3.8 | 254 / 1,259 / 4,432 | 199 / 288 | 16,237 / 23,619 | every turn |
| today + idle eviction | 109.5 | 28.9 | 17.0 | 0 | 3.3 | 261 / 1,238 / 4,353 | 186 / 278 | 16,256 / 23,602 | every turn |
| (a) keep | 109.8 | 29.6 | 18.1 | 0.74 | 3.0 | 284 / 1,335 / 4,542 | 3.2 / 343 | 16,205 / 23,609 | 1,517 / 516 |
| (b) release, eager | 109.3 | 28.6 | 17.3 | 0 | 3.3 | 259 / 1,244 / 4,328 | 185 / 280 | 16,231 / 23,580 | every turn |
| (c) 6.6 ms (2 x swap) | 109.7 | 29.1 | 13.9 | 0.32 | 3.1 | 278 / 1,351 / 4,499 | 3.8 / 344 | 16,248 / 23,560 | 2,111 / 642 |
| (c) 100 ms | 109.7 | 29.5 | 19.4 | 0.36 | 3.0 | 264 / 1,413 / 4,507 | 3.2 / 270 | 16,304 / 23,585 | 1,219 / 143 |
| (c) 1 s | 109.6 | 29.6 | 23.6 | 0.42 | 3.0 | 260 / 1,420 / 4,822 | 2.6 / 238 | 16,350 / 23,627 | 745 / 45 |
| (c) 5 s | 109.5 | 29.6 | 25.4 | 0.58 | 3.0 | 257 / 1,412 / 4,690 | 2.3 / 203 | 16,532 / 23,685 | 458 / 15 |
| (d) 6.6 ms | 110.0 | 29.6 | 13.2 | 0.33 | 3.1 | 276 / 1,369 / 4,301 | 3.6 / 348 | 16,317 / 23,560 | 2,051 / 600 |
| (d) 100 ms | 109.9 | 29.6 | 17.1 | 0.38 | 3.1 | 278 / 1,406 / 4,402 | 3.0 / 295 | 16,259 / 23,627 | 1,109 / 124 |
| (d) 1 s | 109.7 | 29.5 | 20.1 | 0.43 | 3.0 | 268 / 1,394 / 4,696 | 2.5 / 268 | 16,473 / 23,628 | 711 / 39 |
| (d) 5 s | 109.6 | 29.6 | 22.8 | 0.59 | 3.0 | 262 / 1,420 / 4,639 | 2.3 / 226 | 16,519 / 23,656 | 443 / 8 |

Seat idle = held by an agent in a tool call while a runnable agent waits; seats empty = nobody in the seat while
a runnable agent waits (shares of seat time). Other cells (`policy.csv`) say the same: 64 / 32: 103.7 .. 105.2 tok/s,
first token p50 26.5 -> 2.0 .. 2.5 s; 128 / 32: 108.4 .. 109.4, 84 -> 2.3 .. 3.5 s; 128 / 48: 112.4 .. 113.5. Findings:

1. No tool-wait policy changes throughput (109.2 .. 110.0) or completion time (-0.2 .. +1.8 %) beyond noise. Tool
   waits are 0.7 % of an agent's life; even (a) idles only 0.74 % of seat time, and (c) / (d) 0.3 .. 0.6 %.
2. Keeping the seat moves waiting between turns to waiting between agents: 70 to 91 % of the turns continue on
   their seat (first token p50 199 -> 2.3 .. 3.8 s), the others queue longer (seat wait p95 +6 .. +13 %).
3. Swaps do not fall when seats are kept, except at the 6.6 ms threshold (15.0 -> 13.2 per 1,000 tokens): kept
   seats turn over through the 64-token quantum (a pushed-out state leaves at once) instead of through turn ends.
4. Lazy vs eager: (d) moves 5 to 15 % fewer states than (c); time effect below 0.3 %. Measured on the GPU earlier:
   no difference between lazy and idle eviction. Lazy is the right default; nothing to build.
5. The predictor hardly matters: (d) 1 s with a per-agent mean: 109.7 tok/s, 808 releases (84 back within 100 ms);
   oracle: 109.7, 631 (0); class prior: 109.7, 711 (39).
6. Where seats are really lost: 9,635 of 12,792 rotations (75 %) hit the 2 s limit, because the buffer freed for
   the incoming context is taken by a context seated in the same `rotate()` or by a prefetch at submit; meanwhile
   nobody is seated. Removing the limit (diagnostic row `trace_no_2s_wait`) gives 4 x the rotations, 3 x the
   swaps, first token p50 199 -> 64 s, max park wait 423 -> 151 s, and the same tok/s (108.8). The same model
   gives 16 such steps on the synthetic 256 run (measured: 18). On real-shaped load this is a prediction.

## 5. Recommendation and GPU tests

**Seat counts worth a short test**: 64 agents: **48 and 64** (64 removes the queue: seat wait p95 166 -> 0.5 s; KV
fits up to 24k contexts). 128 and 256 agents: **48** (64 only if rows above 32 turn out cheap and contexts stay
<= 24k). 16 / 24 seats: never (-4 .. -13 % tok/s for 0.5 .. 0.9 GiB more KV).
**Tool-wait policy**: keep today's release with lazy eviction as the default. If first-token wait of continuing
turns matters (interactive use), put (d) behind a switch: lazy, class prior (`sleep N` exact), release only when
somebody waits and predicted remaining wait > **100 ms** (about one step; alternative 1 s). The threshold follows
the step time, not the swap cost: a swap costs 6.6 ms, a lost place a queue cycle. Expected: tok/s +-1 %, first
token p50 down 10 to 60 x, seat wait p95 up to +13 %. It is not a throughput measure.

**Runs** (20 min each, cool the GPU to the same start temperature, record temperature and clock):

    HOUSHO_NATIVE_BATCH=1024 HOUSHO_STATE_SEATS=<n> HOUSHO_NATIVE_KV_GIB=<12.0 | 11.0 | 10.1 for 32 | 48 | 64> HOUSHO_STEP_LOG=<file> \
      build/trace_replay <model> tests/data/traces/load_default_p32.trace.json --max-sessions 16 --replicate <4 | 8 | 16> --time-limit 1200 --out <json>

| order | agents (replicate) | seats | SIMULATED tok/s lin / pess | rows per step lin | `seats_blocking` |
|---:|---|---:|---|---:|---:|
| 1 | 64 (4) | 64 | 140.1 / 118.9 | 51.0 | 0 |
| 2 | 64 (4) | 32 | 129.2 | 28.2 | 536 |
| 3 | 64 (4) | 48 | 133.9 / 121.8 | 39.7 | 514 |
| 4 | 128 (8) | 32 | 132.6 | 23.9 | 545 |
| 5 | 128 (8) | 48 | 139.1 / 126.9 | 32.5 | 528 |
| 6 | 256 (16) | 32 | 100.9 | 27.4 | 519 |
| 7 | 256 (16) | 48 | 105.2 / 102.2 | 39.5 | 496 |

Measure: generated tok/s; from the step log the time of decode-only steps against decoding rows (8 .. 64); peak
process VRAM; `seats_blocking`, `rotations`, `idle_blocked_seat_s`, park wait p95 / max, first-token wait; errors;
the replay hash (must be equal for all seat counts of one agent count). Decision rules, fixed now:

- Run 1 alone settles the unmeasured step time. Fit ms per decoding row over 33 .. 64 rows. **<= 2.7 ms**: 48 / 64
  seats are expected to give >= +2.5 %; go on with runs 3, 5, 7. **>= 3.6 ms**: no throughput gain from more than
  32 seats; then only run 3 (64 agents, for the wait) is worth doing. In between: runs 2 to 7 decide.
- A seat count replaces 32 for an agent count if tok/s is >= +3 % at equal start temperature, or (64 agents only)
  if tok/s is >= -2 % and seat wait p95 falls by half. Peak VRAM must stay <= 79.0 GiB, errors 0, hashes equal.
- Simulator check: if `seats_blocking` in runs 2, 4, 6 is under 100 (predicted ~520: an incoming context pending
  for ~80 % of the run), finding 6 is wrong and the seats-empty column is overstated.
- Policy (d), once it exists behind a switch: 128 agents / 32 seats, on and off. Accept if tok/s >= -2 %,
  first-token wait p50 <= 1/5 and park wait max <= +25 %; otherwise leave it off.

## Limits

- **Depends on the unmeasured > 32-row step time**: every tok/s and completion advantage of 48 and 64 seats (the
  sign flips between `lin` and `pess`) and the 48 / 64-seat predictions of the test table. Not dependent: the VRAM
  plan, all 16 / 24 / 32-seat rows, the policy comparison at 32 seats, and that waits fall with more seats (seat
  wait p95 at 256 agents: 1,259 -> 1,154 s even in `pess`).
- One trace (27 sessions, 8 tasks, budget 12k to 24k) repeated as identical copies; a 48k budget means fewer
  compactions and less re-prefill, which it cannot show. Sessions run all their turns (measured ones hit limits).
- Not modelled: agent-side time between turns, temperature, `defragment()`, host-tier capacity, SSD (never a swap
  target here). Transfer counts are ~20 % low; the 2 s blocking is validated on one synthetic point only.
- Policies (a), (c), (d) do not exist in the scheduler; their rules are this simulator's design. `scheduler.cpp`
  was being edited by another task meanwhile; described is commit `cdce096`.
