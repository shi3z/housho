# Stall rebuild against stall notice appended (registered 2026-12-24, before any run)

Finding that motivates it (logs of four runs, `docs/compaction-without-rebuild.md`): with a 48,000-token budget every
compaction was a stall rebuild (the context is rebuilt after 12 turns without a file change or a new test outcome),
none was caused by the budget; 34–37 % of all evaluated prompt tokens were such rebuilds.

## Conditions

One binary (`housho-serve` of branch `vcm3-speed`, commit recorded per run), kernel switches off, no state seats, mode
D, `think_budget` 512, `token_budget` 20,000, the 8 pilot tasks (tuning tasks), 8 concurrent, one attempt.
Options of both: `context_budget` 48,000 = `context_budget_max`, `compact_target` 0.25, `stable_prefix` true (the
options of the earlier `rp48` runs).

* **A** — stall: the context is rebuilt with the notice (behaviour so far).
* **B** — `stall_append`: the same notice is appended after the tool results of the turn; nothing evaluated before
  is evaluated again. The context is rebuilt only when it passes the budget.

Two runs, order A B then B A, each start below 70 °C. The earlier `rp48` runs used another binary and are not pooled
with these.

## Reported per run

Tokens evaluated again and their share of all evaluated prompt tokens (target: 10 % or less); time of new prefill,
of repeated prefill and of decode (from the step-kind counters of this binary: pure-decode and mixed step time
measured, the split inside mixed steps by rows and marked as attribution); generated tokens/s over wall time; solved
of 8, by task; solved per GPU-hour and per kWh; missing scores as missing; stalls detected, stalls answered by an
appended notice, rebuilds; repeated actions = tool calls whose command is identical to one of the session's previous
12 calls (from the session trace); recovery after a stall = turns from the stall to the next file change or new test
outcome, and the share of stalls followed by another stall without progress in between; largest context length,
KV pages in use at most, state memory; temperature, clock, throttle share.

## Rule fixed in advance

`stall_append` is taken forward (and the snapshot-branch compaction is built on it) only if, in both runs, its
repeated-prefill share is at most 10 % and its solved per GPU-hour is not below A of the same run. It is dropped if
stalls per session rise by more than half, or if the share of stalls followed directly by another stall doubles.
Two runs of 8 tasks do not establish a difference in solving ability; solved counts are reported as observations.

## Known properties of condition B (noted before any run)

* The notice text is the same in both conditions. Its sentence "everything those calls returned is kept for you
  below" describes a rebuilt context; in B the results are simply still in the context above the notice.
* The appended notice is not archived: a later budget rebuild does not show it again.
* The runtime's list of recent calls (used to refuse an immediately repeated identical call) is cleared by a rebuild
  and not by an appended notice, so B refuses repeated calls over a longer stretch than A. This is part of what B is.
* Recovery after a stall counts file changes and new test outcomes; outcomes of forks are tallied separately.
* Per-stall, progress and compaction events come from the `events` array of the session records (binary `234e117`
  or later); metrics by `scripts/stall_metrics.py`.

## Amendment before any run (2026-12-24): the cost of the longer context is part of the verdict

Avoiding rebuilds keeps more tokens in the context. Reported in addition, per run: mean and largest context length
over time; ms per step and its relation to context length (pure-decode steps and mixed steps separately, from the
step-kind counters); time of repeated prefill saved against time added per step; KV pages in use (mean, largest),
KV and state bytes moved to and from the host; generated tokens/s over wall time.

The rule above is tightened: `stall_append` is taken forward only if, in both runs, in addition to the repeated
prefill share (at most 10 %) and solved per GPU-hour (not below A), its generated tokens/s over wall time is not
below A of the same run. The repeated-prefill share alone decides nothing.
