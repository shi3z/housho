# Muse Glimmer: append-only context, step A and B (registered 2026-12-25 07:50, before any run of it)

Development comparison on the 8 tuning tasks, not an official score. Official task definitions, limits and
verifiers unchanged; hidden tests are never shown to the agent and no verifier output is read for this work beyond
the reward. Target of the programme: repeated prefill at or below 10 % of wall time in real agent load, never
bought with the solved count.

This is a NEW comparison. The 8-agent comparison at 48,000 (`docs/muse-stall-append-protocol.md`) ended "not taken
forward" under its own rule and is not pooled with this one or reinterpreted. The comparison "at the chosen budget"
registered in `docs/muse-context-budget-protocol.md` stays as written and is separate (8 agents).

## Why again (measured, `docs/muse-duplication-census.md`)

With 16 agents at 48,000 (`muse_p16_b48k_pfx`) 28.3 % of the prompt rows were evaluated again (10.8 % of wall) and
91 % of those rows followed a stall (19 stall rebuilds, 1 budget rebuild). Stall rebuilds came far below the budget
(context 12K-36K in `muse_stall_A2`). The stall rebuild is the largest remaining duplicate.

## The append-only configuration

Everything already evaluated stays evaluated until the budget is reached:
`context_budget` = `context_budget_max` = 48,000, `compact_target` 0.25, `stable_prefix` true, and
`"stall_append": true` (the stall notice is appended after the tool results; no rebuild on a stall).
Server: `housho-serve` build v13 of `muse-int` (sha256 per run), ring on, `HOUSHO_PREFIX_WAIT=1`,
`HOUSHO_DUP_CENSUS=1` (counters only), pool 48 GiB, 48 places x 65,536, 4 snapshots, `--prefill-chunk 1024`,
official sampling (1.0 / 0.95 / 64), default reasoning strength, mode D, `token_budget` 20,000.

## Step A: stall rebuild (A) against appended notice (B), 16 concurrent, 8 tasks x 2 attempts

* A = the configuration above WITHOUT `stall_append`. `muse_p16_b48k_pfx` (run before this registration, build v9,
  otherwise the same options) is reported beside the new runs but does not enter the rule.
* B = the configuration above.
* Order B1, A1, B2, A2 (four runs of about 45 minutes; each starts at or below 70 C and is hot within minutes).
  If GPU time allows only one pair, the rule below is applied to that pair and the result is called provisional.

Reported per run: rows evaluated again (share of prompt rows, share of wall), by cause; solved of 16 by task;
solved per GPU-hour; generated tokens/s over wall; stalls, stalls directly followed by another stall, appended
notices; time-outs (AgentTimeoutError share); largest context; KV in use per pool; census counters; host load;
temperature and clock.

**Rule.** `stall_append` becomes part of the append-only configuration only if ALL hold:
1. in every pair, B's repeated-prefill share of wall time is at or below 10 % and below A's;
2. solved, summed over the B runs, is not below solved summed over the A runs (same number of runs each);
3. solved per GPU-hour and generated tokens/s over wall, each averaged over the B runs, are not below the A average;
4. stalls per session in B are at most 1.5 times A's, and the share of stalls directly followed by another stall
   is at most twice A's;
5. no run shows harness errors other than time-outs, server errors or "KV cache is full"; B's time-out share is
   not above A's by more than 2 trials of 16 (averaged).
If 1 holds and 2-5 are mixed, the result is "repeated prefill removed, not adopted": no default changes.
A result in favour changes no default by itself; it sets the configuration for steps B-D.

## Step B: stable part first, volatile part late (audit before any run; a run only if the audit finds tokens to win)

Audit items, from the code and the compaction events of existing runs: order of the rebuilt prompt
(system prompt + tools | header, request, activity log | requests, notes, pins, files, notice, working memory, file
pages, recent activity), where the declared prefix ends (`cache_prefix`), how often a rebuild reused more than the
system prompt, why not when not (snapshot evicted with 4 snapshots; token boundary), and the tokens a full hit rate
would save. A change is made only behind a switch, and only if the audit shows at least 2 % of prompt rows to win;
otherwise the numbers are recorded and nothing is built.
