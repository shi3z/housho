# Cooperative multi-agent workload: protocol (registered 2026-12-25, before any GPU run of it;
# revised 2026-12-25 09:20, still before any GPU run: private context per worker added on the owner's direction)

**What this is.** Throughput of COOPERATIVE multi-agent work: N workers on ONE repository, each with a different
assignment, all needing the same common material. It is a separate family from the Terminal-Bench runs, which measure
throughput on INDEPENDENT tasks (every trial another task in its own container, nothing to share but the system
prompt). The two families are never mixed in one table.

**Material.** Public repository llama.cpp (https://github.com/ggml-org/llama.cpp, MIT), commit
`15dd768f9eafca0a24d9e2e063876d8034019a57`, read with `git show` from the read-only copy on this machine
(`make_material.py`; file hashes in `data/SOURCE`). Not a benchmark task, not an evaluation repository, no secrets,
nothing from any benchmark task set, no experience archive. `material.txt`: repository structure, an index of the
public C API (one declaration per line, 237 functions), README.md, AGENTS.md, include/llama.h, include/llama-cpp.h,
docs/build.md, common/common.h. The common context of length L is the system turn + the first L tokens of that
material, so a longer common context is the shorter one plus more material.

**Assignments.** 64, fixed in `data/assignments.json`, each about a different function among the first 64 of the
index (inside every common context; the driver refuses to run otherwise): "reply with exactly one line: the
declaration of `f` as it stands in the index". Worker k of every cell gets assignment k.

**Private context (suffix after the fork).** Besides the common part every worker has P tokens of its own before
its assignment: short 128, medium 512, long 2,048 tokens ("private notes": an excerpt of the same repository's
material from behind every common context, token 33,000 on, a different excerpt for every worker; excerpts overlap
when P is long). Nobody shares them. The assignment (about 60 tokens) and the generated part follow.

**Scoring (mechanical, fixed here).** A worker succeeds if it ends its turn within 1,024 generated tokens and its
user-visible answer, all whitespace removed, contains the expected declaration (return type, name, parameter list),
all whitespace removed. Nothing else counts; the scoring is not changed after a run. "Completed" = ended its turn.

**Arms** (`coop_bench.cpp`; the same system turn, the same L material tokens, the same assignment text):
* `independent` - INDEPENDENT START: every worker starts alone with its assignment and brings the material into its
  own context after it (what a worker does that fetches the files itself). Nothing can be shared.
* `fork` - PRELOAD AND FORK: a parent context evaluates the common part once; each worker is a fork of the parent
  (existing mechanism: `Scheduler::create(parent)`, page tables only, copy on write) and gets its assignment.
* `auto` - no parent: every worker submits common part + assignment at once and declares the common part as its
  prefix (existing mechanism: prefix snapshot + `HOUSHO_PREFIX_WAIT=1`).
The assignment and the private notes stand before the material in `independent` and after it in the other two: that difference belongs
to the approaches and is part of what the success count compares.

**Settings.** Muse Glimmer 1.5 30B Q4_K, native engine of `muse-int` (binary sha256 per run), ring on, pool 48 GiB,
official sampling (1.0 / 0.95 / 64), the template's default reasoning strength, seed (k + 1) x 7919 for worker k in
every arm, at most 1,024 generated tokens, prefill chunk 1,024, `HOUSHO_DUP_CENSUS=1` (counters only). One run per
cell. Cells of one script run back to back on a hot GPU (sustained load; temperature and clock printed).

**Cells** (L = 2K, 8K, 16K, 32K = 2,048 / 8,192 / 16,384 / 32,768 common tokens; N workers; P private tokens).
* Agent count, short private context (P = 128), N = 8, 32, 64: `fork` and `auto` all 12 cells; `independent`
  2K x {8, 32, 64}, 8K x {8, 32, 64}, 16K x {8, 32}, 32K x 8.
* Private-context length at N = 32, P = 512 and 2,048: `fork` at all four L; `independent` at 2K and 8K.
* Not run, for GPU time only (0.5 M to 2.2 M prompt rows = 12 to 70 minutes of prefill each): `independent`
  16K x 64, 32K x 32, 32K x 64 at P = 128, and 16K / 32K x 32 at P = 512 / 2,048; `auto` at P > 128 (its rows equal
  `fork`'s). Their prompt rows are arithmetic (N x prompt length), marked so; no time or success is claimed for them.

**Reported per cell, logical and physical never mixed.** Physical prefill tok/s (rows the GPU evaluated per
second of the cell's wall time); logical prefill tok/s (prompt tokens the workers have in their contexts, shared
ones included, per second); physical decode tok/s (generated tokens per second; logical decode is the same number,
no same-state forward sharing exists); dedup ratio = 1 - physical / logical prompt tokens. Prompt rows evaluated; rows of the common part evaluated beyond once (repeated); time until
all workers started (from the start of the run, the preload included); TTFT p50 / p95 / max; generated tokens/s
over wall; wall seconds per completed assignment and per successful assignment (one process owns the GPU, so wall =
GPU time); completed and success of N; KV in use per pool (global / local), bytes saved by sharing and share ratio
= saved / (in use + saved), sampled while every worker still holds its context; census counters (decoding rows
that share history in the same pass).

**Reading the result.** Preload and fork is judged by success count AND total computation together: fewer rows
with fewer successes is not a gain. With one run per cell at temperature 1.0, a difference of success of less than
about 2 sqrt(N p (1 - p)) workers between arms is within sampling noise and is reported as "no difference shown".
The combination with shared-prefix attention is measured when branch `muse-spa` delivers a validated kernel.

## Addendum 2 (registered 2026-12-25 10:58, before any of these runs): repeated measurements and metric definitions

Every cell above is ONE run. The main conditions are measured three more times under identical conditions:

| condition | common | workers | private |
|---|---|---|---|
| 1 | 2,048 | 32 | 128 |
| 2 | 2,048 | 32 | 2,048 |
| 3 | 8,192 | 32 | 128 |
| 4 | 8,192 | 32 | 2,048 |
| 5 | 16,384 | 8 | 128 |
| 6 | 2,048 | 64 | 128 |

(Condition 6 was added at 11:07, before any of these runs: in the single runs the automatic arm had 27 % more wall
than the fork arm at 2K x 64 on identical rows and identical generated tokens (19,614 in both); both phases were
slower by a similar factor and the clock samples of the two scripts differed (915 vs 1,215 MHz at 60 s), so the
hypothesis is thermal state. The repeats from <= 68 C decide it.)

Revision 11:07 (before any of these runs), after a review of the single runs:

- IDENTICAL PROMPTS. In drivers up to v18 the independent arm put the assignment BEFORE the common material (the
  layout of a prefix-unaware harness) while fork and auto put it after: a different prompt, and the workers generated
  a different number of tokens (mean 204-206 against 286-306 at 2K), so per-assignment times were confounded. From
  driver v20 on the independent arm submits exactly the token sequence a fork worker holds (same text, same order,
  same seeds), with no declared prefix; the old layout is kept as the separate arm `unaware` and all earlier
  `independent` cells are relabelled `unaware` in the summary.
- ONE BUILD. All arms of all repetitions use `coop_bench.v20`. The single runs came from v16 and v18.
- WORK-NORMALISED METRICS, reported next to wall per assignment: `generated_per_completed`,
  `prompt_rows_per_completed`, `work_rows_per_completed` (prompt rows evaluated + generated tokens, i.e. the rows the
  GPU computed), `wall_ms_per_work_row`.
- Until the repeats exist every ratio from this workload is PROVISIONAL (one run, thermal state and generated tokens
  not matched).

- Arms: independent start (`HOUSHO_PREFIX_WAIT=0`), automatic prefix sharing (declared prefix, `HOUSHO_PREFIX_WAIT=1`),
  preload and fork. Everything else equal (binary `coop_bench.v20`, batch 1,024 / 128, pool 48 GiB, official sampling,
  the same seeds per worker).
- Every arm of every repetition is its own process (model loaded anew), started only when the GPU is at <= 68 C
  (wait of at most 10 minutes; the start temperature is printed). Order of the arms: repetition 1 independent, auto,
  fork; repetition 2 auto, fork, independent; repetition 3 fork, independent, auto.
- During the process `nvidia-smi` is sampled every 5 s: temperature, SM clock, power draw, utilisation, throttle
  reasons. Reported per run for the samples with utilisation >= 50 %.
- Reported per condition and arm: mean and min-max over the three repetitions. The earlier single runs are not
  mixed into these statistics (they ran back to back on a hot GPU, several cells per process).
- Generator: `scripts/gpu_slot/int/gen_coop_rep.sh` (54 scripts).

Metric definitions (as computed by `coop_bench.cpp`):

- `wall_s`: from the start of the cell (before the preload of the fork arm, before the first submission of the other
  arms) until the last worker's result has been collected. Model loading is not included.
- `wall_s_per_completed` ("wall per assignment") = `wall_s` / number of assignments whose turn ended. It is total
  elapsed time divided by completed assignments, NOT the time one assignment takes.
- `done_*_s`: per assignment, time from the start of the cell to the completion of that assignment (for the fork arm
  the preload is included); mean, p50, p95 over the workers.
- `own_*_s`: per assignment, time from the first batch that carried the worker's own job to its completion
  (`t_total - t_queue` of the scheduler; for an automatic-sharing waiter the time held back for the prefix is NOT
  included, it is part of `done_*_s`); mean, p50, p95.

## Addendum 3 (registered 2026-12-25 10:58, before any of these runs): three-level cell

Question: can the existing snapshot/fork mechanism express several levels of common context without a new manager?
Cell: level 1 = the 2,048-token common part (system turn, structure, API index), level 2 = the next 8,192 material
tokens ("project"), level 3 = 4,096 material tokens per work group (2 groups, taken from material tokens 16,000 and
24,000 on), 16 workers per group (32 in all), each with one assignment (`arm:2048:32:0`). Arms, all submitting or
inheriting exactly the same token sequence per worker:

- `uncached3`: every worker submits all three levels itself (independent start, single flight off);
- `flat3`: levels 1+2 preloaded once and forked; every worker evaluates its group's level 3 itself;
- `hier`: fork of a fork of a fork: level 1 context -> level 2 context -> one context per group -> workers;
- `auto3`: every worker submits everything with ONE declared boundary at the end of level 3, single flight on.

Checks: (i) identity: with `--greedy` the replies of all four arms must be token-identical (reply hash; first
differing worker reported otherwise). (ii) official sampling: rows, wall, completion distribution, success, K/V in
use, one run per arm, each its own process at <= 68 C. Expected rows (arithmetic, before the run): uncached3
32 x 14,336 + tails; flat3 10,240 + 32 x 4,096 + tails; hier 10,240 + 2 x 4,096 + tails; auto3 2 x 14,336 + tails
(the single declared boundary cannot share levels 1+2 across the groups).

## Addendum 4 (registered 2026-12-26, before any of these runs): hierarchical prefix scaling

Driver `benchmarks/coop/hier_bench.cpp` (frozen as `hier_bench.v24`), mode `tree`. Cooperative workload, not
Terminal-Bench. A level is a context; a deeper level is `Scheduler::create(parent)` followed by
`generate(extra tokens, max_tokens = 0)`; a worker is `create(group context)`. Nothing else is used: no prefix
manager exists or is added. These are the entry points other lanes may rely on (stable):

    CtxId root  = sched.create();                 sched.generate(root,  level1_tokens, {max_tokens = 0}).get();
    CtxId group = sched.create(root);             sched.generate(group, group_tokens,  {max_tokens = 0}).get();
    CtxId w     = sched.create(group);            sched.generate(w, private_tokens + question, params);
    sched.release(...) in any order: a context keeps the K/V pages it needs when its parent is released.

Every arm gives each worker exactly the same token sequence (levels of its path, private tokens, question):
`hier` (every level once per node), `flat` (level 1 shared only), `uncached` (nothing shared, no declared prefix),
`auto` (one declared boundary at the end of the last level, single flight). Official sampling, default reasoning
strength, `--max-tokens 256` (a reply that reaches 256 tokens counts as completed; the question has no scored answer:
this cell measures cost, not success - success was measured in the three-level cell of addendum 3).

STAR DESIGN around the centre cell (levels 2,048 + 8,192 + 4,096; branch 1,1,2; 32 workers; private 0). One factor
at a time; a full grid is not run.

| factor | values | arms |
|---|---|---|
| workers | 8, 16, 32, 64, 128, 256 | hier, auto at every N; flat at N <= 64; uncached at N <= 32 |
| depth (same 14,336 tokens per path, one chain, 32 workers) | 1, 2, 3, 4, 8 levels of equal length | hier |
| level-1 (common) length | 2,048, 8,192, 16,384 | hier, flat |
| group length (last level) | 1,024, 4,096, 16,384 | hier, flat |
| private length per worker | 0, 512, 2,048 | hier, flat |

Recorded per run: prompt rows evaluated, logical prompt tokens, wall, preload time, fork time (creating all worker
contexts, until the scheduler has applied them), release time (all contexts released and the pool counted back),
K/V positions and bytes in use while everything is alive, bytes saved by sharing, share ratio, completion p50 / p95
(from the start of the cell, and from the worker's own first pass), whether the pool is back at its start.

MAIN CONDITIONS, 3 repetitions each, every run its own process started at <= 68 C, arm order rotated across the
repetitions, temperature / clock / power / throttle reasons sampled every 5 s:
 M1 centre cell: hier, flat, auto, uncached;  M2 128 workers: hier, auto;  M3 depth 8 against depth 1: hier.
All other cells of the star are single runs (each its own process from <= 68 C) and are reported as such.
NOT RUN (stated in advance): combinations of two varied factors; flat above 64 workers and uncached above 32 (1-4 M
prompt rows each); depth above 8; more than 2 groups per level except where the depth series needs none; workers
above 256.

## Addendum 5 (registered 2026-12-26, before the runs): dynamic groups, fit estimate, progress bound

- DYNAMIC HIERARCHY (`hier_bench --mode dynamic`, greedy): root; group A and 4 workers; group B created from the
  root while A generates; one worker of A cancelled; the root released while its descendants live; group C forked
  from the state of a worker of A after its turn; group A and its workers released (its private positions must come
  back, what C needs must stay) and C's workers generate after that; a declared prefix parked and reused; everything
  released. Checks: cells in use fall at the end of group A and are 0 at the end, the pool is back, no K/V page is
  referenced, every reply (11) equals an uncached context evaluating the same tokens alone. CPU: scripted engine.
  GPU: with `HOUSHO_MUSE_KV_CHECK=1` (strict page table: a step that reads a page its sequence does not hold is
  refused) and once without. Existing API only; no switch was needed.
- FIT ESTIMATE DEFAULT (`HOUSHO_MUSE_KV_FIT_CAP`, on by default for Muse from this commit): `hier_bench --mode
  mixed`, 32 independent workers submitted together, every 4th with a long prompt (16,384 tokens; second cell: every
  8th with 32,768), the others 512 tokens, official sampling, 128 generated tokens. On against off, order on, off,
  off, on, each run its own process from <= 68 C. Reported per class (short, long): wait for the first pass, first
  token, completion (mean, p50, p95, max), the admission order, memory deferrals, errors. Reading rule fixed in
  advance: the default "worsens fairness" if the short class's p95 completion or wait grows by more than the on / on
  and off / off spread, or the long class is admitted later on average; whatever is found is reported.
- PROGRESS BOUND regression (`prefix_wait_test`, CPU cases added: creator cancelled, released, paused under the
  short bound; advancing creator under the short bound): GPU re-run of the whole case list with the defaults, the
  pressure cases, and 64K x 8 with nothing set.

## Addendum 6 (registered 2026-12-26 08:05, before the runs): ownership regression, undeclared common beginnings, memory columns

- OWNERSHIP of a prefix in flight (commit 25c9dad, `tests/prefix_wait_test.cpp` "ownership (virtual clock)" cases).
  `HOUSHO_PREFIX_WAIT_VCLOCK=1` makes the bound count scheduler passes (one pass = one second) and
  `Scheduler::test_stall()` keeps an admitted context from advancing, so the cases do not depend on machine speed.
  `HOUSHO_PREFIX_WAIT_TEST_OLD=1` restores the behaviour before the fix and exists only to show that the cases catch
  it. GPU slot `3zzbf2a`: case list with the defaults (prefill chunk 1,024 and 128), the same list with the old
  behaviour (expected: the ownership checks FAIL), memory pressure, 64K x 8. A new tag is added only if the first,
  third and fourth parts pass and the second fails as expected.
- UNDECLARED COMMON BEGINNINGS (`HOUSHO_PREFIX_AUTO_LCP`, default off, commit 46f2b67). Arm `auto` declares one
  boundary per worker (the end of its last level) and nothing about the levels. With the switch, a context whose
  prefix nobody is creating is held for a creator IN THE SAME SCOPE whose prefix begins with the same tokens (at
  least `HOUSHO_PREFIX_AUTO_MIN` = 512) and has not yet passed that point; the creator parks there as well. Slot
  `3zzbf2b`: centre cell in the order autolcp, hier, auto, hier, autolcp; a tree of 16 groups under 4 (levels
  2,048 / 4,096 / 4,096, 64 workers) hier, autolcp, auto. Question fixed in advance: does `auto` + switch evaluate
  the same number of prompt rows as `hier` (19,455 in the centre cell), with equal replies, and what does it cost in
  waiting (queue p95) and wall. Single runs except the centre cell (two each); no claim beyond these two shapes.
- MEMORY COLUMNS (all tree runs from here on): Global K/V and Local K/V in use are separate columns; total VRAM is
  its own column (peak `memory.used` of nvidia-smi, sampled every 5 s; runs before this addendum did not sample it).
  The pools are allocated in full at start, so a smaller Global K/V does NOT show as a smaller total VRAM; a
  reduction of Global K/V is never reported as a reduction of total VRAM. Also per run: wait of each worker for its
  first pass (mean, p50, p95, max), generated tokens / wall, and generated tokens / time after the last worker
  started (arithmetic, an approximation of the decode phase, not a measured decode speed).

## Addendum 7 (registered 2026-12-26 08:22, before the runs; replaces the slot plan of addendum 6 for the switch)

- `HOUSHO_PREFIX_AUTO_LCP` ON THE GPU (binary v29, commit of this addendum). Shape: the centre cell (levels
  2,048 / 8,192 / 4,096, 2 groups), official sampling, 256 generated tokens. Arms `hier` (explicit fork-of-fork),
  `auto` (one declared boundary), `autolcp` (`auto` + the switch). MAIN conditions 32 and 128 workers: 3 repetitions,
  each run its own process from <= 68 C, arm order rotated (slots `3zzbf2b`, `3zzbf2e`, `3zzbf3c`). 64 and 256
  workers: single runs. One tree of 16 groups under 4 (64 workers): hier and autolcp, single runs.
  Recorded per run: prompt rows evaluated, wall, first token of every worker counted from the start of the run
  (mean, p50, p95), wait for the first pass, Global K/V and Local K/V in use (separately), pool capacities, peak
  `memory.used`, management cost (fork, release, preload, snapshot parking, pass planning time), reply hash.
  Reading rule fixed in advance: the switch is PROPOSED as default (never switched here) only if in every main
  condition (a) the reply hash equals `hier` and `auto` in all repetitions, (b) rows are within 1 % of `hier`,
  (c) mean wall is not above `auto` and within the repetition range of `hier` + 5 %, (d) first-token p95 is not
  worse than `auto`, (e) no error, time-out or give-up; and the CPU and GPU case lists pass. Anything else is
  reported as measured with the switch left off.
- CAUSES OF RE-EVALUATED PREFIX ROWS (`HOUSHO_PREFIX_AUTO_DIAG=1`, default off): one cause per starting context -
  late (a creator was past the common point), concurrent (another context is evaluating the same rows and was not
  waited for), overlap (a parked snapshot begins alike but is not a prefix), evicted, gave up, short (< minimum).
  Diagnostic runs are separate from timed runs (tags `_diag`).

## Addendum 8 (registered 2026-12-26 08:28, before the runs): no declared boundary

`HOUSHO_PREFIX_AUTO_FULL=1` (default off, implies the switch of addendum 7): a fresh context whose job declares no
boundary is searched as if its whole prompt but the last token were its prefix; nothing is parked there unless
another context asks for exactly that. Same scope only; fresh contexts only (position 0, nothing before).
CPU cases (`prefix_wait_test` "auto full"): together (ideal = the token trie of a scope), three waves (first alone,
then the rest, then one added last), two scopes. GPU slot `3zzbf2f` (binary v30): that case list with the strict
page table; centre cell, arm `uncached` + switch at 32 workers (twice) and 128 against `hier`; the mixed workload
of addendum 5 (independent prompts, no common beginning above the minimum) switch on / off / off / on for the cost
of looking: wall, pass-planning time, completion p95. Reading rule: "not worth it" for a workload if the wall or
the short class's p95 with the switch is above the off / off spread. Not covered: contexts that are not fresh; a
context that ran alone leaves no snapshot, so one arriving after it shares nothing with it.

## Addendum 9 (registered 2026-12-26 08:30, before the runs): Global / Local K/V pool split

The two pools are allocated at start from one budget, split so that the number of sequences of `ref` positions is
largest (`ref` = positions per sequence, or `HOUSHO_MUSE_KV_REF_CTX`). Arithmetic for 48 GiB and `ref` 65,536:
about 54 sequences, so the Local pool holds the windows of about 54 contexts whatever their length. Question: with
more, shorter contexts, is Local exhausted while Global has room. New counting-only fields in the pool report:
`fit_refused_this_pool_only` (steps refused because this pool had no room while the other had),
`fit_refused_both_pools`, `pages_free_min_at_fit_checks`. Slot `3zzbf3d` (binary v31): 128 independent 2K
prompts with `ref` 65,536 (twice), default (= the benchmark's positions per sequence), 16,384; the three-level
cell at 128 workers with `ref` 65,536 and default; 128 mixed prompts (every 4th 16K) with both. Reported: wall,
completion p50 / p95, memory deferrals, refusals per pool, fewest free pages per pool, pool capacities. A change of
mechanism (moving capacity between the pools at run time) is NOT built: the pools are separate allocations with
different page sizes; the existing variable is the lever, and the result is a table of the best `ref` per workload.
