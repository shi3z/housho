# Prefill amplification: where 59 prompt tokens per generated token came from

Status 2026-12-21. Analysis of existing measurements and of the code; no new GPU run (the GPU is serving the
registered comparison). What is derived from data and what still has to be confirmed by a run is marked.

## 1. Summary

* The 59 : 1 of the 16-context load test is a property of that synthetic load and of its 5-minute window. It is
  not caused by the memory tier: **no prompt token was evaluated again because of a KV eviction, and no code
  path does that.** Evicted pages are copied back (25 restores, 39.1 GB); nothing is recomputed.
* The load generator itself asks for about 20 prompt tokens per generated token at any number of contexts: each
  time a context reaches 64,000 positions it drops it and evaluates 56,000 tokens again (its model of a
  compaction). 96.6 % of the prompt tokens of the turns completed in the window were such rebuilds.
* The rest of the factor (20 → 59) is starvation of the decoders while rebuilds are queued: a step that carries
  a 1,024-row prompt chunk takes 1.7 to 2.1 s at these context lengths, and every generating context gets one
  token per step. With 16 contexts there was a prompt chunk in 95 % of the GPU time.
* In the registered agent runs (8 sessions, context budget 12,000 to 24,000 tokens, no host tier) the ratio is
  1.6 to 3.1, and 34 to 59 % of the evaluated prompt tokens are rebuilds after compaction. That rebuild is
  triggered by the *logical* context budget, not by memory: these runs had no eviction, no memory wait and no
  deferred prompt.

## 2. The load test, decomposed

`tests/bench_sched_mix.cpp` as run by `scripts/vcm_load.sh`: every agent loops over "evaluate ~400 tool tokens,
generate ~300 tokens"; when its context would pass 64,000 it is released and 56,000 tokens are evaluated into a
new one. Between rebuilds a context grows by about 6,300 tokens, that is 9 turns: 56,000 + 9 × 400 = 59,600
prompt tokens for about 3,000 generated ones. **The load asks for about 20 : 1 by construction**, at 4, 8 or 16
contexts alike.

From the per-step traces (`results/native_cuda/vcm_load/a*_ctx64k.steps.csv`, 301 s each):

| Contexts | Steps | GPU busy | Prompt rows | Generated | Ratio | Time in steps with a prompt chunk | ms per row in those steps | Decode-only step | Largest gap between steps |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 2,180 | 301 of 301 s | 119,336 | 5,410 | 22.1 | 202 s (67 %) | 1.69 | 48 ms, 2.5 contexts | < 10 ms |
| 8 | 1,594 | 301 of 301 s | 122,978 | 8,961 | 13.7 | 215 s (71 %) | 1.74 | 59 ms, 5.6 contexts | 10 ms |
| 16 | 396 | 302 of 303 s | 170,957 | 2,896 | 59.0 | 288 s (95 %) | 1.67 | 66 ms, 7.3 contexts | 10 ms |

Classes of the prompt tokens in these runs (the generator has only three kinds of input; the initial prompts are
evaluated before the measured window):

| Class | 16 contexts |
|---|---|
| Initial prompt | 0 in the window (16 × 56,000 before it) |
| New tool output | 3.4 % of the prompt tokens of completed turns |
| New user input | 0 (none in this load) |
| Rebuild after compaction at the context limit | 96.6 % of the prompt tokens of completed turns |
| Rebuild after a stall | 0 (none in this load) |
| Rebuild after KV eviction | 0 (38 evictions, 25 restores, pages copied back) |
| Thought fork, evaluation probe | 0 (none in this load) |

The generator counted classes only for turns that completed in the window; the 170,957 rows of the window
include rebuilds still in progress at its end, which it did not classify. The split of *all* rows of a window
needs the counters added on the `vcm2` branch (section 5).

What the table shows:

1. **The GPU was never idle and transfers did not slow the steps measurably.** Gaps between steps stay under
   10 ms, and a row costs the same with 38 evictions (1.67 ms) as with none (1.69 ms). The time the compute
   stream spent waiting for a page transfer was not measured separately in this run; at this resolution it is
   not visible.
2. **Prompt evaluation at 56,000 to 64,000 positions runs at about 590 rows per second** (throttled GPU). One
   rebuild is about 100 s of GPU time. That, not memory, bounds the load: at 20 : 1 the GPU can sustain about
   30 generated tokens per second in total, which is what 8 contexts reached (29.8).
3. **With 16 contexts the window caught the queue of rebuilds.** Prompts share a step's room equally
   (`prefill_policy` 0), so sixteen rebuilds advance together and none finishes early; while any is queued,
   every step carries a full chunk and lasts about 1.7 s; generating contexts then produce 0.6 tokens per
   second each instead of 15. Generation is delayed, not lost: the GPU did more rows per second than with 8
   contexts (575 against 438), but they were prompt rows.
4. Over a time long against one round of rebuilds (16 × 100 s = 27 min) the ratio must return to the 20 : 1
   the load asks for, since every context does the same cycle. **This is an inference from the generator's
   loop, not a measurement**; the 5-minute window is shorter than one round. It is the first thing the long
   run of section 5 has to confirm or refute.

The direct cause of 59 : 1, then: a load that rebuilds 56,000 tokens for every 6,300 new ones, measured over a
window shorter than its own cycle, on a scheduler that lets queued rebuilds stretch every step to two seconds.

## 3. The registered agent runs, every prompt token in one class

Server-side ledger of the finished pilot runs (`scripts/prefill_classes.py`,
`docs/figures/prefill_classes_pilot.csv`). 8 sessions, one hour, binary `build-ledger`, host tier off.

| Run | Generated | Prompt evaluated | per generated | Initial | New tool output | Memory lookup | Rebuild after compaction (limit and stall) | compactions / of which after a stall | Rebuild after KV eviction | Fork (re-evaluated at fork + plan) | Probe | Other | Unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | 210,271 | 350,388 | 1.67 | 4,380 | 130,936 | 3,852 | 207,888 (59 %) | 40 / 10 | 0 | 0 | 0 | 2,538 | 794 |
| T512 | 189,310 | 443,420 | 2.34 | 6,532 | 164,882 | 15,502 | 247,774 (56 %) | 40 / 19 | 0 | 0 | 0 | 4,337 | 4,393 |
| DYN | 204,730 | 335,151 | 1.64 | 4,380 | 139,929 | 8,074 | 179,916 (54 %) | 37 / 11 | 0 | 0 | 0 | 2,533 | 319 |
| T8192 | 206,378 | 347,488 | 1.68 | 4,380 | 139,951 | 10,099 | 190,246 (55 %) | 38 / 9 | 0 | 0 | 0 | 2,538 | 274 |
| T16384 | 213,119 | 391,978 | 1.84 | 4,380 | 162,630 | 12,995 | 208,914 (53 %) | 40 / 12 | 0 | 0 | 0 | 2,783 | 276 |
| AIR | 365,445 | 708,589 | 1.94 | 4,380 | 265,750 | 71,659 | 340,356 (48 %) | 24 / 5 | 0 | 39,240 | 0 | 7,612 | −20,408 |
| AIRI | 319,197 | 997,493 | 3.13 | 4,380 | 660,850 | 16,686 | 338,410 (34 %) | 21 / 2 | 0 | 18,118 | 0 | 8,182 | −49,133 |

Notes on the classes:

* *New user input*: not a class of its own in this ledger. These tasks have one instruction, which is in the
  initial prompt; notices of the runtime are in *other*.
* *Rebuild after compaction*: the ledger of this binary does not separate what triggered a compaction. The
  counts are given (all compactions / those the stall rule triggered); the tokens are not split. The `vcm2`
  branch records the trigger with the tokens.
* *Rebuild after KV eviction*: zero in every run, and it could not be otherwise: the host tier was off, and
  there was no eviction, no memory wait and no deferred prompt (`mem_waits` 0, `mem_defers` 0).
* *Fork*: tokens branches evaluated as tool output are in *new tool output* (478,524 of AIR's and 799,464 of
  AIRI's prompt tokens were evaluated in branches); the column is what a fork itself re-evaluated, and plans.
* *Unclassified* is the difference between the scheduler's count and the agents' classes. In the two fork runs
  the agents classified 3 to 5 % more than the scheduler evaluated; the cause is not isolated. Known, documented
  in [token-ledger.md](token-ledger.md), not corrected here.

In these runs the amplification is 1.6 to 3.1, not 59, and more than half of it is the rebuild after a
compaction. That rebuild is a consequence of the logical context budget of the agent (12,000 tokens, growing to
24,000) and of the rule that a recurrent state is only valid for exactly the prefix it was computed from: a
compacted context has a new prefix, so it is evaluated from the first changed token on. A memory tier cannot
remove this cost. What can: compacting less often (a larger logical budget, now that memory no longer argues
against it), compacting to a lower mark, and keeping the stable part of a compacted context at its front so
that a parked snapshot covers it (in one AIR session, 10,760 tokens were served that way).

## 4. Does physical memory force a compaction or a re-evaluation anywhere?

Read from the code of `build-ledger`:

| Path | Triggered by memory? | Re-evaluates? |
|---|---|---|
| Compaction in the agent runtime | No: by the logical budget (`context_budget`) and by the stall rule | Yes, by design |
| Eviction of a sequence's pages and recurrent state to host memory | Yes | No: copied back (`restore`), all or nothing |
| A prompt held back because the pool cannot hold all of it (`mem_defers`) | Yes | No: it waits |
| A context set aside because the pool is full (`mem_waits`) | Yes | No: it waits, until another context ends |
| **Parked prefix snapshots dropped when the pool or the sequence table is full** | **Yes** | **Yes: the next prompt with that prefix evaluates it again** |
| Host memory full | Yes | No: the page stays on the GPU; if nothing can be freed, an explicit error |

One path lets a memory shortage cause prompt evaluation: dropped prefix snapshots. The runs above had no memory
pressure (no wait, no deferred prompt), but the number of dropped snapshots is not in their exported statistics,
so that it did not fire there is likely and not shown. Under pressure it would. The redesign moves snapshots into the tiers instead of dropping them.

Two more findings that are not re-evaluation but belong to the same problem:

* A context set aside for memory waits until another context **ends its turn**. There is no bound on that
  wait and no rotation; with long turns (a 20,000-token deliberation) a waiting agent can be idle for minutes.
* When the host tier is full, nothing can be evicted any more. 128 contexts of 64,000 positions are 226 GB of
  pages; the machine has 125 GB of RAM.

## 5. What follows

Design: [vcm-v2-design.md](vcm-v2-design.md). Work on branch `vcm2`, built separately; the binaries of the
registered runs are not touched.

To be measured before any claim (queued behind the registered runs; nothing of it has run):

1. The same load for longer than one round of rebuilds, to confirm or refute point 4 of section 2.
2. The matrix 4 to 128 contexts × 8K, 32K, 64K, with the initial prompts and the steady state separated, with
   and without rebuilds (pure eviction and restore), every prompt row of the window in one class, transfer
   time and stalls measured.
3. Prompt policies and the rotation of section 3 of the design against the current scheduler, same load.
