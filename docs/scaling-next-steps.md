# After VCM2: seat policy, re-prefill, and a minimal VCM3

Written 2026-12-23. Every statement is marked **measured** (from a run on this machine),
**simulated** (a model fed with saved logs; not a measurement) or **estimate** (arithmetic).
Nothing in this document has been implemented.

## 0. What VCM2 established (measured, tag `vcm2-64agents-verified` on branch `vcm2`)

- KV pages, recurrent (GDN) state and sampler state come back bit-exactly after eviction to
  host memory and to the SSD file; no prompt token is evaluated again because of an eviction
  (`results/native_cuda/vcm2/check`, all 10 checks passed).
- 64 concurrent agents run without error at 8,192, 32,768 and 65,536 positions; re-prefill
  caused by eviction is 0 in every cell.
- Limit: 64 sequence slots beside a 12 GiB pool. 128 slots fail at start (section 4).
- Open: fairness without rotation (up to 215 s without a seat, 20 of 64 agents without a token
  at 65,536), and the cost of fixed-quantum rotation (down to 43 % of the throughput at
  64 x 65,536 with a quantum of 16 tokens). Most cells ran thermally limited (section 5).

## 1. Where the time of real agents goes (measured, saved logs)

`scripts/agent_time_split.py` over 184 sessions of 23 pilot runs (94.5 session-hours, 8 agents
per run, no eviction occurred in any of them):

| | share of session wall time |
|---|---|
| in the model (queue, prefill, decode) | 83.0 % |
| waiting for a tool | 7.5 % (per run 5 to 37 %) |
| other (client, sandbox round trips) | 9.5 % |

Tool calls: 16,291. Duration p50 0.08 s, p90 0.46 s, p99 32 s, max 300 s. 629 calls (3.9 %)
last longer than 5 s and hold 88.7 % of all tool time; calls over 30 s hold 67.4 %.

Consequence: a context that waits for a tool is almost always back within half a second; the
waiting time that could be given to somebody else sits in a few long calls.

## 2. Seat policies on these logs (simulated)

`scripts/seat_policy_sim.py`: N agents replay saved lead-agent turns (prompt tokens,
generated tokens, tool durations); K contexts fit on the GPU; step time 39.5 ms + 1.71 ms per
decoding row + 0.94 ms per prefill token (coefficients measured at 8,192 positions without
throttling); eviction 0.21 s and restore 0.053 s at 32,768 positions (measured), doubled for
65,536. 30 simulated minutes, three seeds.

- A: no rotation; a context that needs a seat takes the least recently used one that is not in a turn
- B: A + fixed quantum of 64 generated tokens
- C: only contexts that have waited for a tool for 1 s or more are put out
- D: C + an active context is put out when the head of the queue waited over 10 s and the active
  one has run a quantum sized so that the transfer is at most 10 % of the interrupted run

Total tok/s (minimum per agent tok/s; evictions), 32,768-position costs, logs with 26 to 37 % tool share:

| agents / seats | A | B | C | D |
|---|---|---|---|---|
| 16 / 7 | 115.1 (4.65; 396) | 107.6 (5.84; 3,124) | 115.1 (4.65; 396) | 110.6 (5.95; 1,944) |
| 32 / 14 | 168.5 (3.64; 689) | 161.5 (4.21; 4,696) | 168.5 (3.64; 689) | 162.3 (4.29; 3,428) |
| 64 / 14 | 153.2 (1.69; 1,622) | 149.9 (2.13; 4,455) | 153.2 (1.69; 1,622) | 149.9 (2.13; 4,455) |

Full tables: `results/analysis/seat_policy_sim_{low,high}_tool.txt`.

Findings (simulated):

1. **C is identical to A in every cell.** The engine already evicts the least recently used
   context that is not in the current step, and that is the context that has waited for a tool
   longest. When seats are scarce almost every resident context is in a turn; the tool-aware
   rule has nothing to choose from. Tool-aware eviction is therefore **not supported** as a
   change worth implementing.
2. Fixed quantum 64 (B) costs 2 to 7 % of the throughput at 32,768-position costs (4 to 11 % at
   65,536) for 3 to 8 times the evictions, and raises the slowest agent's rate by 16 to 26 %.
3. D lies between A and B, and equals B when the queue is long (64 agents): no clear gain.
4. The longest wait for a seat is about 60 s in all four: it is set by the engine's own bound on
   waiting, which applies when a context evaluates a long prompt and generates nothing.

Limits of the model, stated plainly: it reproduces the direction of the measured rotation cost
but not its size. Measured at 64 x 65,536 with a quantum of 16: 43 % of the throughput without
rotation, GPU busy 74 %, prefill per generated token 1.56 -> 4.95. The model predicts a few
percent. Something beyond transfer time (the measured cells also wrote to the SSD tier, and
prefill tripled) is not in the model. The model must not be used to predict absolute numbers.

Decision: none of C or D is implemented. The measurable question that remains is why rotation
at 65,536 triples prefill per generated token; that is a property of the existing code and is
investigated before any new policy.

## 3. Re-prefill from logical compaction (measured breakdown, estimated remedies)

This is independent of eviction (which causes none).

Measured, `scripts/reprefill_breakdown.py` over the pilot runs (context budget 12,000, at most
24,000):

| | baseline D (3 runs) | T512 (2 runs) | AIRI (2 runs) |
|---|---|---|---|
| re-prefill share of all prefill | 56.7 to 59.3 % | 53.8 to 55.9 % | 35.7 to 36.7 % |
| compactions per run (8 sessions) | 40 to 51 | 38 to 40 | 60 to 68 |
| tokens evaluated again per compaction | 4,978 to 5,312 | 6,059 to 6,194 | 4,977 to 5,341 |
| reused from the stable prefix at a compaction | 28.8 to 30.2 % | 25.8 to 26.2 % | 28.7 to 30.2 % |
| generated tokens between compactions | 4,439 to 5,257 | 4,694 to 4,733 | 4,694 to 5,080 |

Measured earlier (2026-12-20, one 45-minute run each, `results/official_benchmarks/dev_opt/abc_20261220`):

| condition | compactions | re-prefill share |
|---|---|---|
| 12K budget | 55 | 66.7 % |
| 28K budget | 23 | 59.5 % |
| 60K budget, rebuild to half, stable prefix, host tier | 8 | 40.0 % |

Why a larger budget alone does not reach 10 % (estimate): a rebuild writes a new summary in
front of the kept tail. Recurrent state depends on every earlier token, and attention keys
were computed from hidden states that depend on it, so nothing after the first changed token
can be reused; only the unchanged prefix (system prompt, tools: 26 to 30 %) is. With a rebuild
to a fixed fraction of the budget, the tokens evaluated again per cycle grow with the budget
just as the new tokens per cycle do, so the share does not fall with size; it fell in the
table only because sessions ended after fewer cycles.

What does remove it (estimate from measured session sizes): the total of new tokens of a
session (initial prompt, tool output, generated) is p50 44,380, p90 96,529, max 124,870 over
40 sessions (30-minute limit). The model's context length is 262,144. With a logical limit of
128,000 positions, 97.5 % of these sessions never compact, and re-prefill is zero for them.
Memory: 26.4 KiB per position, i.e. 1.1 GiB at the median and 3.2 GiB at the limit per agent;
8 agents need 9 to 26 GiB, which is more than the 12 GiB pool in the worst case and is what
the VCM2 host tier is for.

Not known, to be measured before adopting: decode step time and answer quality at 60,000 to
128,000 positions (the 60K run above solved no task, as did the other two, so it says nothing
about quality), and whether thinking text that is stripped today has to stay (stripping
changes tokens in the middle and forces the same recomputation as a compaction).

Candidates, in order of expected effect per change (all unverified):

1. Logical limit 128,000 with compaction only as a last resort; host tier on. One pilot run
   against the registered baseline is the minimal test. Target: re-prefill share at or below 10 %.
2. Compaction that only appends: the rebuilt context keeps the old prefix up to a recorded
   position and replaces only the tail. The recurrent state and KV at that position are exact
   by construction (same tokens), so reuse rises from the stable prefix to the whole kept part.
   Needs a snapshot of the recurrent state at the cut (58.6 MiB each) taken when the position
   is passed; a state cannot be recovered afterwards from KV pages.
3. Fewer compactions at the same budget (a lower rebuild target): fewer cycles, but each
   evaluates about the same tokens again; small effect expected.

Not allowed and not considered: reusing recurrent state or KV behind a changed token.

## 4. VCM3, minimal design (estimate; no code)

Problem (measured): every sequence slot has its recurrent state on the GPU from the start.
128 slots abort when the 12 GiB pool is allocated (`steady_a128_ctx8192_rt0`): 77.3 GiB were
in use before the pool.

Design: separate the number of logical agents N from the number of physical state slots S on
the GPU.

- The engine keeps S state buffers (S = the largest step batch that is worth running, 32 to 64)
  and a table agent -> slot or "not resident".
- A non-resident agent's state lives in pinned host memory (one 58.6 MiB block), its KV pages
  on the host or SSD tier as today. Bringing an agent in is one state copy plus its pages; the
  existing ownership and event rules for pages in transfer apply unchanged to the state block.
- State on the host is the exact bytes of the GPU buffer (float16 as stored); no precision
  change, no re-evaluation.
- Slots are reassigned only at the points where the scheduler already seats and parks contexts.

| | 64 agents (today) | 128 agents | 256 agents |
|---|---|---|---|
| state on the GPU, all slots resident (today's scheme) | 3.7 GiB | 7.3 GiB (does not fit) | 14.6 GiB (does not fit) |
| state on the GPU with S = 32 | 1.8 GiB | 1.8 GiB | 1.8 GiB |
| state in host memory (N - S agents) | 1.8 GiB | 5.5 GiB | 12.8 GiB |
| KV at 8,192 positions each, all tiers | 13.2 GiB | 26.4 GiB | 52.8 GiB |
| KV at 32,768 positions each, all tiers | 52.8 GiB | 105.6 GiB | 211.2 GiB |
| of which beyond 12 GiB pool + 80 GiB pinned host (SSD) at 32,768 | 0 | 13.6 GiB | 119.2 GiB |

Transfer per seat change at 32,768 positions (measured sizes and times): 0.92 GiB out
(208 ms, 4.4 GiB/s) and 0.92 GiB back (53 ms, 17 GiB/s). At 140 tok/s total and a quantum of
64 tokens that is 2.2 changes per second, 2.0 GiB/s each way: half of the measured eviction
rate. At 65,536 positions the same schedule needs 4.0 GiB/s out, at the measured rate itself;
this is consistent with the collapse measured at 64 x 65,536 with short quanta, and it is an
estimate, not an explanation that was verified.

Host memory is 125 GiB in total; 80 GiB pinned is the configured maximum. 256 agents at 32,768
positions therefore depend on the SSD tier for more than half of their pages; that case is
reported as an estimate only.

First step, when implementation is allowed: print the engine's allocation breakdown at start
(weights, pool, state, per-slot tables, workspaces) so that the 77.3 GiB at 128 slots is
accounted for by measurement instead of by subtraction.

## 5. Thermal conditions

Runs longer than a few minutes at 16 or more decoding rows reach 84 to 85 C and are clocked
down (1,268 to 1,348 MHz mean against 1,410). Kernel and switch comparisons are made in
short runs that start at 70 C or below and are checked to have stayed at 1,410 MHz; load
cells report their throttled share and are not compared across different shares.

## 6. The file tier: swap slot or store for dormant contexts (2026-12-23)

Measured (branch `vcm2`, `results/native_cuda/vcm3_state_run1`, state alone, 32 state buffers on the GPU, 64 / 128 /
256 logical agents, every block compared at the end, all exact):

| path | per 58.6 MiB state | rate |
|---|---|---|
| GPU to pinned host memory | 3.26-3.31 ms | 17.3-17.6 GiB/s |
| pinned host memory to GPU | 3.15-3.20 ms | 17.8-18.2 GiB/s |
| swap through host memory (out + in) | p50 6.4 ms, max 6.7-10.7 ms | |
| file write (pwrite + fdatasync) | mean 20-46 ms | 1.24-2.90 GiB/s |
| file read (O_DIRECT) | mean 9.1 ms | 6.25-6.31 GiB/s |

A swap that touches the file costs 16-37 ms at the median and up to 206 ms (256 agents), 2.5 to 30 times the swap
through host memory, and one device serves all agents.

Model, not a measurement (`scripts/ssd_tier_sim.py`, `results/analysis/ssd_tier_sim.txt`): 256 agents replaying 48
saved pilot sessions on 32 seats with a 6 s quantum, a context (state + positional pages) either in memory (C contexts
fit) or in the file. Writes are counted, not queued: where the write time exceeds the 7,200 s simulated, the policy
cannot run on one device at all.

| C in memory | policy | file round trips per agent-hour | write time, state + pages, 12,000 positions | the same, 32,768 positions | longest wait for a seat |
|---|---|---|---|---|---|
| 128 | swap, victim = off a seat longest | 76.6 | 1,122 + 6,060 s | 1,121 + 16,524 s | 42 s |
| 128 | swap, victim = next seat furthest away | 43.9 | 643 + 3,469 s | 642 + 9,460 s | 42 s |
| 128 | dormant only (tool wait of 30 s or more; forced after 300 s) | 6.3 | 92 + 496 s | 92 + 1,355 s | 302 s |
| 192 | swap, off a seat longest | 76.5 | 1,121 + 6,052 s | 1,119 + 16,500 s | 42 s |
| 192 | swap, next seat furthest away | 21.9 | 320 + 1,730 s | 320 + 4,724 s | 42 s |
| 192 | dormant only | 3.3 | 48 + 257 s | 48 + 703 s | 300 s |
| 256 | (everything in memory) | 0 | 0 | 0 | 42 s |

What the model says, to be tested before anything is built on it:

* With first-in-first-out seating, "the context that has been off a seat longest" is the next one to be seated: as a
  victim it is the worst choice, and the number of round trips then does not depend on how much memory there is (76.5
  at 48 and at 192 contexts). The engine's pressure eviction of positional pages is of this kind (least recently used
  among the contexts outside the current step). Whether this is behind the measured collapse of rotation at 65,536
  positions (section 0) is a hypothesis; it has not been examined.
* Contexts that wait for a long tool call are rare when 256 agents share 32 seats (24-42 such victims in two hours):
  most of an agent's time is waiting for a seat. "Dormant" in practice means "not admitted": the 3-10 round trips per
  agent-hour of that policy are almost all the forced ones after 300 s, and its longest wait is that bound.
* As a swap slot the file does not work at these sizes: 4,700 to 16,500 s of writing in 7,200 s at 32,768 positions.
  The recurrent state is 6-15 % of the bytes; the positional pages decide.
* All 256 contexts fit in memory at 12,000 positions (94 GiB of state and pages against 125 GiB of host memory plus the
  GPU pool); at 32,768 positions 128 fit in 115 GiB.

Policy adopted for the next steps: the file is not a seat-rotation target. Rotation happens between the GPU and pinned
host memory only; a context goes to the file when it is not admitted to the rotating set, and comes back when a place
in that set is free. Not implemented; the engine's disk tier is still the overflow of the host tier.
