# Muse Glimmer: stall rebuild against stall notice appended (registered 2026-12-25, before any run)

Muse variant of `docs/stall-append-protocol.md` of the main repo (old model). Development comparison on tuning
tasks, not an official score. `stall_append` has so far only run on a scripted engine under Muse.

Motivation measured on Muse (runs `muse_p8`, `muse_p16`, default options, context budget 12,000): 25 % / 28 % of the
wall time was re-prefill after compaction; of 61 / 104 compactions 45 / 79 were caused by the 12,000-token budget and
16 / 25 by stalls. Muse can hold long contexts, so both causes are removable: the budget by a larger budget, the stall
rebuild by appending the notice.

## Conditions

One binary: `housho-serve` of branch `muse-int` (sha256 and commit recorded per run), default kernels (tensor-core
linears + fast attention), KV ring off (8 x 48,000 positions = 19 GiB of 48 GiB), no host tier, official sampling
(1.0 / 0.95 / 64), the template's default reasoning effort. Mode D, `token_budget` 20,000, the 8 pilot tasks, 8
concurrent, one attempt, server `--prefill-chunk 1024`, 48 places x 65,536 positions. Options of both conditions:
`context_budget` 48,000 = `context_budget_max`, `compact_target` 0.25, `stable_prefix` true. The old model's
`think_budget` does not exist for Muse. Official task definitions, limits and verifiers unchanged.

* **A** — stall: the context is rebuilt with the notice (behaviour so far).
* **B** — `"stall_append": true`: the same notice is appended after the tool results of the turn; nothing evaluated
  before is evaluated again. The context is rebuilt only when it passes the budget.

Order A B, then B A if GPU time allows (at least one pair). Every run starts below 70 C; the GPU is at 83-84 C and
throttled within minutes of any run, so all four are steady-state (hot) measurements; temperature and clock are reported.
The earlier `muse_p8` run (budget 12,000) is a third, separate condition and is not pooled.

## Reported per run

Tokens evaluated again and their share of all evaluated prompt tokens (target: below 10 %); time of new prefill, of
repeated prefill and of decode (step-kind counters; the split inside mixed steps is an attribution by rows);
generated tokens/s over wall time; solved of 8, by task; solved per GPU-hour; missing scores as missing; stalls,
stalls answered by an appended notice, rebuilds by cause; largest context length; ms per step; reasoning and visible
tokens per turn; temperature, clock. Metrics by `scripts/summarize_harbor_job.py`, `scripts/time_budget.py`,
`scripts/stall_metrics.py` (copied unchanged from the main repo), `scripts/agent_reasoning_report.py`.

## Rule fixed in advance

As in the main protocol: `stall_append` is taken forward on Muse only if, in every pair run, its repeated-prefill
share is at most 10 %, its solved per GPU-hour is not below A of the same pair and its generated tokens/s over wall
time is not below A of the same pair. It is dropped if stalls per session rise by more than half or the share of
stalls followed directly by another stall doubles. One or two pairs of 8 tasks cannot establish a difference in
solving ability: solved counts are reported as observations, and one pair cannot establish superiority at all.

## Known properties (noted before any run)

* Those of the main protocol (same notice text in both; the appended notice is not archived; the list of recent
  calls is cleared by a rebuild only).
* Longer contexts cost Muse time in the 13 full-attention layers: measured synthetic decode at 64 rows is 70 ms per
  step at 2,048, 83 ms at 8,192 and 137 ms at 32,768 positions. The time saved on re-prefill is weighed against this.
* With `token_budget` 20,000 and 8 agents, sessions end by the token budget or by the task's time limit; a condition
  that wastes fewer generated tokens on re-reading may simply get further inside the same budget.
