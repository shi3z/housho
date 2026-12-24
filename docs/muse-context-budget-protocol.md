# Muse Glimmer: context budget sweep and stall_append at the chosen budget (registered 2026-12-25, before any run)

Development comparison on tuning tasks, not an official score. Official task definitions, limits and verifiers
unchanged; hidden tests are never shown to the agent.

## What the budget is (read from the code, before the runs)

* `context_budget` is an option of the agent session: the prompt length at which the harness rebuilds (compacts) the
  context. It reserves nothing.
* The logical limit of a context is the server's `--ctx-per-seq` (65,536 in these runs; 48 places, so 3.1 million
  logical positions against a pool of 0.97 million physical positions at 48 GiB).
* Physical KV is allocated page by page (64 positions) when a position is written. Admission of a prompt commits what
  the context holds + what is left of the prompt + at most `kv_commit_gen` = 256 positions of generation
  (`Scheduler::step`, "Memory commitment"). A prompt that does not fit is held back whole (`mem_deferred`) until
  others end; a step that finds the pool full sets the largest context aside (`mem_wait`); with a host tier idle
  contexts are evicted to host memory first; a context that cannot fit alone ends with the explicit error
  "KV cache is full". No path writes outside allocated pages.

So the logical limit and the physical commitment are already separate; the sweep measures what a budget costs.

## Sweep

Budgets 16,000 / 32,000 / 48,000 / 61,000 (`context_budget` = `context_budget_max`). The last cell is the "64K"
cell: 61,000 keeps budget + one reply inside the 65,536 positions that were validated against the reference.
Everything else equal: `housho-serve` of `muse-int` (sha256 per run; build v13 for all four, `HOUSHO_DUP_CENSUS=1` counters on: changed before the first run of the sweep), tensor-core linears + fast attention, KV ring
on (default), `HOUSHO_PREFIX_WAIT=1`, pool 48 GiB, no host tier, official sampling (1.0 / 0.95 / 64), default
reasoning effort, mode D, `token_budget` 20,000, the 8 pilot tasks, 8 concurrent, one attempt, `--prefill-chunk
1024`, `compact_target` 0.25, `stable_prefix` true, stall rebuild (no `stall_append`). Order 16K, 32K, 48K, 61K; each
run starts at or below 70 C and is hot within minutes (steady-state numbers; temperature and clock reported).

Reported per budget: prompt rows evaluated again as a share of prompt rows and as a share of WALL time (target
below 5 % of wall), solved of 8 by task, solved per GPU-hour, generated tokens/s over wall, KV bytes in use per pool
(global / local; mean and peak of `/v1/stats` samples every 30 s), compactions by cause, host load.

**Rule.** The chosen budget is the smallest one whose run has a repeated-prefill share of wall time at or below
5 %; if none reaches it, the one with the lowest share. Solved counts are reported as observations and do not enter
the choice: earlier identical pairs (A1/A2) differed by 3 points of repeated share and solved the same number, and
one run of 8 tasks cannot separate budgets by solving ability. A budget is rejected, whatever its share, if its
run shows harness errors, server errors or "KV cache is full".

## stall_append at the chosen budget (a new comparison, separate from the one at 48,000 that ended "not taken forward")

Conditions as above at the chosen budget. A = the sweep run at that budget (stall rebuild); B = the same with
`"stall_append": true`, run after the sweep; then A again if GPU time allows (B is then compared with both).

**Rule.** `stall_append` is taken forward only if B's repeated-prefill share of wall time is at or below 5 % and
below A's, and B's solved per GPU-hour and generated tokens/s over wall are both not below A's (every A that was
run). It is dropped if stalls per session rise by more than half or the share of stalls followed directly by another
stall doubles. A result in favour changes no default: because the comparison at 48,000 failed the same kind of
rule, a second B run confirming it is required first. The 48,000 comparison is not pooled with this one.
