# Scheduling Muse Glimmer: what the scheduler no longer needs, and what it needs instead
Branch `muse-sched` (from `muse-int` dce30b1). CPU-side study: nothing here ran on the GPU. Measurements quoted are
the integration branch's (`results/muse-int/`, `docs/muse-glimmer-status.md`); **every number marked SIMULATED comes
from `scripts/muse_sched_sim.py`** and is a prediction, not a result. Targets (200 / 300 / 400 tok/s under real
agent load, 256 agents x 8K resident, 1,024 logical agents, re-prefill below 10 %) are targets.

## 1. Constraint audit (`src/scheduler/scheduler.cpp`, read with `Engine::state_seats() == 0`)

The old model kept 58.6 MiB of recurrent state per sequence, so the scheduler grew "seats". Muse has K/V pages only.

| old-model mechanism | for Muse | what the code does when `state_seats() == 0` |
|---|---|---|
| state seats (`HOUSHO_STATE_SEATS`, seat count in `rotate()`, `max_outputs <= seats`) | **not needed** | the adapter forces `seats = 0` for a model without state (`engine_native.cpp:73-76`, warns once); `rotate()` is not entered through its seat condition; its `seats > 0` branches (seat count in `fits`, default quantum of 64 tokens, `state_only` eviction) are dead |
| state eviction / reload (`evict_state`, `state_evict_idle`, `state_free`) | **not needed** | `finish()` guards with `state_seats() > 0`; `MuseGpu::evict_state` is empty, `state_bytes() == 0`, `kv_slot_bytes` counts pages only. Nothing charges 58.6 MiB: the constant appears nowhere in scheduler, agent, server or adapter |
| rotation, quantum, the 60 s rule (`rotate()`) | **different form** | only residency of K/V: entered when a quantum is set AND the engine has a host tier (`HOUSHO_KV_HOST_GIB`); bounded by `kv_fits` over both pools alone. Not entered in any Muse run so far (`parks = rotations = 0`). The 60 s fallback bound stays |
| `seats_blocking` (a context seated after 2 s without its pages) | **different form** | can only happen inside host-tier rotation; it is about pages, not a seat. 0 in both Muse replays |
| parked snapshots "holding state" | **needed as is** | a snapshot is a fork: shared global pages, a shared local window, one sequence id; no state. 29 / 48 hits in the replays |
| `defragment()` / relocation of ids | **not needed, but NOT dead** | consecutive ids mean nothing to the native adapter (it groups rows by sequence, one pass per step; `runs` is not a pass count). It still ran: 243 / 304 relocations (0.03 / 0.05 s) in the Muse replays, each a fork + release. Harmless; `defrag_after = 0` for Muse is recommended (not changed here) |
| `n_seq_max`, sequence-id allocation | **needed as is, new role** | an id is what a LOGICAL agent holds for life (also while its tool runs or its pages are on the host). Per id Muse keeps page tables only. Not run above 128 ids |
| row limits (`n_batch` 1,024, `prefill_chunk`) | **needed as is** | `n_batch` is the workspace of a pass and the ceiling of the decode batch; `prefill_chunk` decides how long decoders wait behind prompt rows (a 1,024-row pass: 0.6-1.0 s cool) |
| K/V tiering triggers (`mem_wait`, commitment by `kv_fits`, `prefetch`, lazy LRU eviction in the engine) | **needed, two pools** | `kv_fits` and `kv_free_positions` look at the global AND the local pool; `prefetch` at `generate()` is unconditional for Muse (`state_seats() == 0 ||`) and a no-op without a host tier |
| one forward pass per step, every decoder waits for it | **needed, cheaper** | still the structure. The fixed part fell (27 ms at 1 row), rows are cheap (0.5-1.2 ms), so what a decoder waits for is the prompt rows of the pass: the knob is the chunk or a time budget, not seats |

## 2. Three quantities that the old model tied together

- **L, logical agents**: contexts that exist. Bound: sequence ids (`n_seq_max` - snapshots - 2) and K/V memory
  anywhere: sum of bytes(context) <= GPU pools + host tier (125 GiB machine: about 100 GiB). Beyond that a context is
  dropped and evaluated again. bytes(c) = 13,312 x p + 39,936 x min(p, 2,048 + 64), p = positions not shared with a
  fork or the prefix snapshot, in pages of 64: 0.18 GiB at 8K, 0.48 at 32K, 0.89 at 64K.
- **R, contexts resident on the GPU**: sum of ceil(p_i / 64) <= G and sum of min(ceil(p_i / 64), 33) <= L_pages - headroom of one
  pass, with G x 851,968 B + L_pages x 2,555,904 B <= pool. Measured private capacity in 61.6 GiB: 336 at 8K, 124 at 32K,
  67 at 64K (the formula gives 342 / 127 / 69). The split between the pools is fixed at start for one reference
  length (`HOUSHO_MUSE_KV_REF_CTX`): contexts much shorter than it strand global pages, much longer strand local ones.
- **B, decoding rows of a pass**: <= min(resident runnable decoders, `n_batch`). Bounded by time (TPOT is the step
  time), never by memory: section 4.

L >= R >= B. With seats, R = B = 32 and L was whatever queued for a seat. Now: L by ids and host RAM
(`HOUSHO_MAX_ACTIVE` or the pools decide who runs), R by the two pools, B by `HOUSHO_DECODE_BATCH` /
`HOUSHO_STEP_BUDGET_MS`.

## 3. Residency policy for K/V-only contexts

1. **Resident by default.** A context keeps its pages through tool waits (median 0.13 s in the traces): nothing
   moves unless memory is short. 256 x 8K needs 46 GiB by the formula: no eviction at all.
2. **Eviction on demand, at turn boundaries.** When a job's commitment (rest of the prompt + 256 positions) does not
   fit, the victims are contexts that are in no pass (tool wait, or held outside by admission), longest idle
   first. This is what the engine does today (`KvManager` auto-eviction, LRU) with `HOUSHO_KV_HOST_GIB` set.
3. **Cost.** Bytes to move = global x context + local window: 8K 0.18 GiB = 10 ms each way, 64K 0.89 GiB = 52 ms,
   at the 17.3 GiB/s measured for pinned copies on the old engine (**assumed** for Muse). Re-prefill: 8K is 6-8 s at
   0.77-1.0 ms per row, 64K took 138.6 s measured. Restoring is 600-2,700 times cheaper: never drop a context while
   host memory has room; the SSD is not used.
4. **Running contexts leave only under a bound** (existing `--rotate-quantum-tokens 256 --rotate-max-wait 30`):
   when a job has waited W for memory, or the victim generated Q tokens since it came. Hysteresis that `rotate()`
   lacks and the simulation assumes (**specified, not implemented**): the victim has been resident T_min = 10 s and
   has been in a pass since it came; one victim per waiter. Swap rate <= R / T_min; wait for memory <= W + one pass.
5. **Fairness.** Waiters are served in the order they began to wait; a pushed-out context queues again at the back.
6. **What not to do** (SIMULATED, section 5.4): idle-time hysteresis alone (an idle context protected for 2 s) lets
   the residents keep the GPU among themselves; swapping whenever anybody waits moves more than the link carries.

## 4. Step-cost model (`scripts/muse_step_cost.json`)

    t(pass) = thermal x ( linears(R) + other(R) + local(R) x fill + c_g(R) x sum over rows(context / 1000) x fallback ) + 0.25 ms

R = decoding rows + prompt rows; tables in R, linear interpolation:

| R | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linears, ms (weight pass: 14.4 fixed) | 14.4 | 15.9 | 23.2 | 33.6 | 39.6 | 71.5 | 111 | 222 | 435 | 843 |
| local attention (window full), ms | 3.4 | 4.5 | 6.1 | 11.6 | 14.9 | 24.9 | 44 | 85 | 165 | 462 |
| other (norms, head, launch), ms | 8.3 | 8.4 | 9.2 | 9.4 | 10.9 | 14.5 | 17 | 26 | 49 | 90 |
| c_g, global attention, ms per row per 1,000 positions | 0.47 | 0.078 | 0.055 | 0.049 | 0.035 | 0.030 | 0.036 | 0.036 | 0.036 | 0.036 |

**Measured**: all four tables (decode grid `36a`, `37a`-`37f` for R <= 128; one-sequence prefill `36b` for R >= 256).
**Assumed**: a pass mixing decoding and prompt rows costs what the tables give at R = D + P; c_g independent of the
context; fallback x 1.6 when a pure decode pass has more than 2.23 M positions (streaming kernel, three cells);
decode passes between 129 and 1,024 rows interpolate between a decode point and prefill points (**no decode
measurement above 128 rows**); thermal = 1,410 MHz / clock (1.0 cool; 1.5 = the mean of the two replays; the
tables below use 1.5); K/V bytes and the transfer rate as in section 3.

Validation (`muse_sched_sim.py validate`, output in `results/muse-sched/sim/validate.txt`):

| against | error |
|---|---|
| 24 pure-decode grid cells (1-128 rows x 2K-64K) | mean 1.6 %, max 7.5 % (the 3 fallback cells); others mean 0.9 %, max 2.4 %. The tables come from these cells: this checks the form, not new data |
| 12 prefill cells (256-2,048 rows at 0 / 8K / 32K) | mean 1.3 %, max 2.7 % (same remark) |
| sustained decode, 64 sequences, throttled, 10 windows (independent) | mean 5.4 %, between -11 % and +14 % |
| trace replay, 27 agents (`39a`), whole scheduler, clock from the log | tok/s 117.8 vs 129.7 (-9 %), prompt tok/s -10 %, ms/step +7 %, decode rows 22.0 vs 22.3, TTFT p95 38.7 vs 37.5 s, TPOT p50 +5 %, TTFT p50 1.8 vs 1.9 s |
| trace replay, 54 agents (`39b`) | tok/s 150.9 vs 158.1 (-5 %), prompt tok/s -5 %, ms/step +6 %, decode rows 47.3 vs 47.3, TTFT p95 46.8 vs 45.5 s, TPOT p50 +13 %, p95 +2 % |

The simulator is pessimistic by 5-9 % in tok/s on the two runs that exist. With one constant thermal factor instead
of the logged clock the 54-agent TTFT p95 is off by +154 %: the cool first 40 s of a run matter.

## 5. Simulation: policies x agents (ALL SIMULATED)

Discrete-event model of the scheduler (admission, equal prompt shares, prefix snapshot, commitment, two pools, host
tier) driven by the 27 recorded sessions (754 turns; mean prompt 798 and generation 366 tokens per turn, tool wait
median 0.13 s, compaction when the context reaches the cap), repeated to N agents. These are the OLD model's turn
shapes: Muse's own are not measured. 660 cells in `results/muse-sched/sim/*.json`; no cell deadlocked.

### 5.1 Same work (first 6 turns of every session), 8K cap, throttled GPU (thermal 1.5)
Cell: generated tok/s / mean decoding rows per pass / TTFT p95 s / TPOT p95 s / longest time a runnable context
went without a pass, s. Above 336 contexts the host tier and rotation (Q 256 tokens, W 30 s) are on.

| policy | 32 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|
| (b) continuous = default | 97 / 17 / 68 / 0.4 / 2 | 126 / 37 / 119 / 0.7 / 3 | 162 / 85 / 155 / 1.2 / 3 | 184 / 150 / 373 / 1.2 / 3 | 196 / 207 / 975 / 1.9 / 35 | 201 / 218 / 1837 / 4.1 / 35 |
| (a) width 32, FIFO admission | 97 / 17 / 68 / 0.4 / 2 | 116 / 26 / 99 / 0.4 / 121 | 135 / 27 / 205 / 0.4 / 214 | 147 / 30 / 453 / 0.3 / 463 | 154 / 31 / 982 / 0.3 / 999 | 155 / 31 / 2014 / 0.3 / 2035 |
| (a) width 128 | = (b) | = (b) | = (b) | 179 / 112 / 271 / 1.1 / 300 | 190 / 118 / 666 / 1.1 / 687 | 195 / 122 / 1542 / 1.0 / 1569 |
| (a') decode cap 32, fair rotation | = (b) | 117 / 24 / 119 / 0.8 / 3 | 137 / 29 / 134 / 1.6 / 5 | 148 / 31 / 73 / 3.2 / 11 | 154 / 34 / 218 / 5.9 / 45 | 158 / 42 / 221 / 12.0 / 45 |
| (a') decode cap 128 | = (b) | = (b) | = (b) | 181 / 113 / 297 / 2.4 / 3 | 192 / 122 / 437 / 4.6 / 37 | 197 / 126 / 680 / 8.9 / 38 |
| (c) budget 250 ms, decoders first | 97 / 15 / 75 / 0.2 / 8 | 121 / 27 / 154 / 0.2 / 14 | 138 / 37 / 396 / 0.3 / 20 | 151 / 58 / 763 / 0.6 / 45 | 161 / 104 / 1227 / 1.5 / 62 | 161 / 113 / 2394 / 3.2 / 62 |
| (f) budget 400 ms, one order by waiting time | 96 / 12 / 64 / 0.4 / 11 | 121 / 23 / 121 / 0.9 / 11 | 143 / 36 / 236 / 2.1 / 12 | 168 / 53 / 219 / 3.7 / 12 | 183 / 69 / 209 / 5.9 / 42 | 191 / 76 / 366 / 11.0 / 42 |
| (d) prefill chunk 256 | 98 / 15 / 72 / 0.3 / 2 | 127 / 31 / 148 / 0.4 / 2 | 159 / 55 / 301 / 0.4 / 2 | 177 / 72 / 819 / 0.5 / 2 | 188 / 77 / 1514 / 0.7 / 32 | 194 / 82 / 3037 / 1.5 / 32 |
| (d) prompt rows in passes of their own | 94 / 8 / 74 / 0.3 / 3 | 119 / 12 / 154 / 0.4 / 3 | 150 / 19 / 302 / 0.5 / 3 | 166 / 24 / 745 / 0.5 / 3 | 176 / 27 / 1635 / 0.7 / 35 | 182 / 28 / 3288 / 1.5 / 35 |
| (e) decode priority (128 prompt rows a pass) | 94 / 14 / 79 / 0.2 / 2 | 118 / 25 / 194 / 0.2 / 2 | 143 / 33 / 450 / 0.3 / 2 | 159 / 36 / 936 / 0.3 / 2 | 169 / 39 / 1893 / 0.4 / 31 | 174 / 41 / 3799 / 0.8 / 32 |
| (e) prefill priority (decoders wait) | 96 / 11 / 68 / 0.4 / 4 | 125 / 21 / 114 / 0.7 / 4 | 160 / 44 / 131 / 1.6 / 4 | 183 / 86 / 176 / 2.8 / 4 | 197 / 134 / 439 / 4.5 / 39 | 201 / 148 / 836 / 9.3 / 39 |
| prompts whole, shortest first (`--prefill-policy 1`) | 99 / 19 / 40 / 0.5 / 59 | 134 / 43 / 34 / 1.0 / 71 | 169 / 89 / 88 / 1.1 / 115 | 188 / 153 / 243 / 1.3 / 290 | 200 / 191 / 495 / 2.4 / 527 | 202 / 202 / 594 / 7.0 / 571 |
| budget 400 ms + shortest first | 101 / 18 / 58 / 0.4 / 22 | 135 / 36 / 79 / 0.4 / 72 | 167 / 57 / 159 / 0.4 / 141 | 183 / 72 / 368 / 0.4 / 378 | 191 / 80 / 716 / 1.2 / 610 | 197 / 86 / 1154 / 4.2 / 721 |
| width 128 + budget 400 ms + shortest first | as above | as above | as above | 182 / 72 / 352 / 0.4 / 339 | 191 / 78 / 823 / 0.4 / 805 | 196 / 82 / 1703 / 0.4 / 1762 |

Cool GPU (thermal 1.0), continuous: **134 / 188 / 240 / 275 / 293 / 302 tok/s** at 32 ... 1,024 agents (shortest
first and its budget combinations: -3 % ... +1 % of that). What the table says:

- **No policy moves throughput by more than a few per cent; they move the wait between TTFT and TPOT.** The GPU is
  95-100 % busy from 64 agents on, and 3.1-4.1 prompt rows are evaluated per generated token: tok/s is set by that
  ratio and by the clock (x 1.5 between cool and throttled), not by the order of rows.
- Shortest prompt first is the only policy that gains on both: +1 ... +6 % tok/s, TTFT p95 119 -> 34 s (64) and
  373 -> 243 s (256); price: a long prompt waits (longest gap 71-570 s; the 60 s age rule bounds the QUEUE order,
  not the time to finish). Part of the gain is the prefix snapshot arriving sooner.
- A time budget does what it says for TPOT (p95 0.25 / 0.4 s up to 256 agents) and costs 4-20 % tok/s alone, 0-3 %
  with shortest-first. Beyond 256 resident decoders the decoders alone exceed the budget and it stops holding:
  then the width must be bounded (last row: TPOT p95 0.43 s at 1,024 agents, TTFT p95 28 minutes).
- A fixed small batch (width or cap 32) loses 7 % (64) to 23 % (1,024): rows are cheaper in large passes. Cap 128
  costs 2 % and only matters because passes above 128 decoding rows are unmeasured.
- Chunked prefill mixed with decode is right; prompt-only passes lose 3-10 %. Chunk 256 halves TPOT p95 and doubles
  TTFT p95 at 256 agents; chunk 2,048 does the reverse (TTFT p95 241 s, TPOT p95 2.4 s).
- 200 tok/s is predicted at 512-1,024 agents throttled, or between 64 and 128 cool; 300 only cool at 1,024; 400 in
  no cell of the recorded shape. With generation x 4 and prompts x 0.5, 256 agents: 419 tok/s throttled (5.3).

### 5.2 Context cap (3,600 s of the whole sessions, continuous, throttled)
Cell: tok/s / prompt rows per generated token / share of prompt rows that are re-prefill after compaction /
GPU global + local GiB at peak / host GiB at peak.

| cap | 32 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|
| 8K | 116 / 3.6 / 43 % / 2+3 / 0 | 151 / 3.7 / 42 % / 5+5 / 0 | 178 / 3.5 / 38 % / 9+10 / 0 | 181 / 3.6 / 30 % / 16+20 / 0 | 177 / 3.7 / 20 % / 18+27 / 22 | 170 / 4.0 / 1 % / 18+27 / 84 |
| 32K | 110 / 2.3 / 11 % / 6+3 / 0 | 150 / 2.3 / 7 % / 13+5 / 0 | 189 / 2.3 / 6 % / 23+10 / 0 | 197 / 2.5 / 0 % / 18+10 / 27 | 186 / 3.1 / 0 % / 10+10 / 58 | 154 / 4.5 / 0 % / 7+10 / 103 |
| 64K | 100 / 2.1 / 3 % / 8+3 / 0 | 142 / 2.1 / 0 % / 16+5 / 0 | 186 / 2.1 / 0 % / 18+6 / 15 | 189 / 2.6 / 0 % / 10+6 / 38 | 176 / 3.2 / 0 % / 6+6 / 66 | 149 / 4.5 / 0 % / 4+6 / 107 |

**Re-prefill below 10 % needs a 32K cap (7 % at 64 agents) or more, not a policy**: at 8K the sessions compact every
few turns and 30-43 % of all prompt rows rebuild what was just dropped (the low shares at 512 / 1,024 are sessions
that did not get far in an hour). A larger cap costs per-row time (global attention) and residency: 124 contexts at
32K, so host traffic starts at 256 agents. The pool split here is for the cap; 1,024 agents at 32K / 64K need
103-107 GiB of host memory, more than the 100 GiB assumed: not feasible as is.

### 5.3 Workload shape (256 agents, continuous, throttled): tok/s
recorded 184; generation x 2: 264; generation x 4: 326; prompts x 0.5: 308; prompts x 2: 97; generation x 4 with
prompts x 0.5: 419. The prompt : generation ratio decides more than every policy of 5.1 together.

### 5.4 Residency (1,800 s of the whole sessions, continuous, throttled)
| agents x cap | residency | tok/s | re-prefill | TTFT p95 s | TPOT p95 s | wait for memory p95 / max s | host GiB | moved GiB | running contexts pushed out | restores within 5 s of eviction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 x 8K | idle LRU only (engine today) | 174 | 0 % | 1616 | 1.2 | 1173 / 1207 | 48 | 259 | 0 | 1080 |
| | + idle contexts protected 2 s | 153 | 1 % | 2292 | 1.2 | 1893 / 1906 | 24 | 125 | 0 | 1418 |
| | rotation, W 30 s (section 3.4) | 171 | 0 % | 1979 | 3.2 | 31 / 31 | 64 | 6622 | 35718 | 234 |
| | swap whenever anybody waits | 164 | 0 % | 1639 | 5.6 | 4 / 5 | 61 | 76529 | 474384 | 475400 |
| | no host tier: drop and re-prefill | 124 | 34 % | 2361 | 1.2 | 1691 / 1832 | 0 | 0 | 0 | 0 |
| 256 x 32K | idle LRU only | 198 | 0 % | 307 | 1.1 | 297 / 322 | 19 | 307 | 0 | 329 |
| | rotation, W 30 s | 184 | 0 % | 295 | 2.2 | 31 / 31 | 20 | 1532 | 5174 | 279 |
| | drop and re-prefill | 88 | 53 % | 807 | 1.2 | 633 / 728 | 0 | 0 | 0 | 0 |

Idle-only eviction is the fastest and moves the least, but a context can wait 20 minutes for memory: the bound
that the rules require comes from rotation (wait <= W + one pass, 2-7 % tok/s, 3.7 GiB/s of copies at 1,024
agents; W 60 s halves the copies) or from an admission width. Thrashing moves 42 GiB/s: more than the link. Dropping costs 29-56 % of the throughput.

## 6. Implemented (all default-off; with none set the scheduler takes the old code path)
| switch | effect |
|---|---|
| `HOUSHO_DECODE_BATCH=<n>` (alias `HOUSHO_DECODE_ROWS_MAX`) | at most n decoding rows a pass, the n served longest ago (order: last pass, then id); the others sit out with their token kept |
| `HOUSHO_STEP_BUDGET_MS=<t>` | time budget of a pass: decoders first while the predicted time fits, then prompt rows (never below `prefill_min`); prediction a + b x rows + g x rows x context/1000, rescaled by the measured step time (EMA, clamp 0.5-4: follows throttling) |
| `HOUSHO_SCHED_AGING=1` (with a budget) | decoders and prompts in ONE order by the time since their last pass |
| `HOUSHO_SCHED_MAX_WAIT_S=<s>` (default 10, 0 = none) | a context that waited longer is in the next pass over cap and budget: bound = s + one pass |
| `HOUSHO_STEP_COST=a:b:g` | cost coefficients (default 26 : 0.61 : 0.036 ms) |
| `HOUSHO_MAX_ACTIVE=<n>` | admission width (`cfg.max_active`) for binaries without the flag |
| `trace_replay --agents / --max-active / --rotate-quantum-tokens / --rotate-max-wait` | N logical agents from the 27 sessions; existing knobs exposed |

Row selection is off in deterministic mode; `HOUSHO_PREFILL_POLICY` is ignored with a warning when it is on
(`--prefill-policy` composes). Residency: idle LRU eviction and Q / W rotation exist and need no code; minimum
residency, "has been in a pass", one victim per waiter and the idle-waiter-first order of section 3.4 are
**specified only** (they belong in `rotate()` and in the engine's victim choice, outside this branch's files).

Tests, CPU only: `tests/sched_policy_test.cpp` on the scripted engine (40 agents x 4 turns, 11 configurations,
35 checks, log in `results/muse-sched/sched_policy_test.log`): the tokens of every turn and the rows given to every
sequence are identical under every policy; cap 4: no context sits out more than 9 passes (bound 11); a 30 ms wait
bound holds (33.6 ms <= 30 + one pass, 888 forced rows) and without it the gap is 92 ms; nobody starves; counters are
zero by default. `agent_prompt_golden` is identical with the switches on (Muse) and for the old model (default and
with a cap of 1); `serve_mock_test.sh` passes. **No policy has run on the GPU.**

## 7. Recommended configuration (from SIMULATED results; confirm with the runs below)
| logical agents | configuration | simulated effect vs default (throttled, 8K) |
|---|---|---|
| 64 | `--prefill-policy 1`; `HOUSHO_STEP_BUDGET_MS=400` when TPOT matters | 126 -> 134 tok/s, TTFT p95 119 -> 34 s; with the budget 135 tok/s, TPOT p95 0.71 -> 0.41 s, TTFT p95 79 s |
| 256 (8K: all resident, no host tier) | the same; `HOUSHO_DECODE_BATCH=128` until passes above 128 rows are measured | 184 -> 188 tok/s, TTFT p95 373 -> 243 s; with the budget 183 tok/s, TPOT p95 1.25 -> 0.43 s |
| 1,024 | `HOUSHO_KV_HOST_GIB=100`, `--seqs` >= 1,030, `--prefill-policy 1`, `HOUSHO_MAX_ACTIVE=128` + budget 400 ms (bounded TPOT, long queue) OR `--rotate-quantum-tokens 256 --rotate-max-wait 30` (bounded wait for memory, TPOT p95 4-7 s) | 196 tok/s, TPOT p95 0.43 s, TTFT p95 1,700 s; or 202 tok/s, TTFT p95 594 s, TPOT p95 7.0 s. 8K cap only |

A cap of 32K rather than 8K wherever the pool allows (<= 124 resident): it is the only lever on re-prefill.

## 8. GPU runs needed, and what is not verified
`scripts/gpu_slot/sched/` (README there): 14 trace replays, each <= 18 minutes after a cool-down to 68 C, with
temperature and clock printed; 54 agents (default, shortest-first, budget 250 + shortest-first, cap 32, aging,
840 s), 108 and 256 agents (default, shortest-first, budget, cap); `compare.py` checks that the turns generated the
same tokens. Not queued.

Not verified: (1) every policy number above; the simulator was 5-9 % low against the two replays that exist, both
at <= 54 agents. (2) Decode passes above 128 rows (73-86 % of the passes at >= 256 agents under the default) and the cost of mixed
passes. (3) The transfer rate and stalls of the host tier on Muse, and ring + host tier under the scheduler: the
1,024-agent rows rest on them entirely. (4) More than 128 sequence ids. (5) Muse's own turn shapes. (6) The budget's
cost coefficients on the GPU (they rescale, but the first passes use the defaults). (7) The simulator counts, and
does not model, a running job outgrowing its commitment (up to 181 events in a cell). (8) `defrag_after = 0` for
Muse. (9) The hunk in `step()` will conflict textually with `HOUSHO_DECODE_ROWS_MAX` on `muse-int`: keep one.
