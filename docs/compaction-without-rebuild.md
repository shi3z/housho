# Compaction without rebuilding the prefix (design note, 2026-12-24)

Analysis of four existing runs plus design options. Nothing was run, built or changed for this note. Numbers
marked *replay* are arithmetic on logged turn sizes, not measurements; the measured budget comparison is
registered in `docs/context-budget-protocol.md`.

Runs (all under `results/official_benchmarks/dev_ladder_ledger/`, mode D, 8 pilot tasks, `think_budget` 512,
`token_budget` 20,000, server `--snapshots 4`, 65,536 positions per sequence; source `command.txt`):

| short name | directory | session options beyond T512 |
|---|---|---|
| base, base_r2 | `pilot_think_T512_tok20k`, `..._r2` | none: `context_budget` 12,000, `context_budget_max` 24,000 |
| rp48, rp48_r2 | `pilot_think_T512_tok20k_rp48`, `..._rp48_r2` | `context_budget` 48,000, `context_budget_max` 48,000, `compact_target` 0.25, `stable_prefix` true |

`rp48` is not LEAN: `strip_thinking` is off, and the rebuild target is 0.25 × 48,000 = 12,000 tokens.
`keep_recent` was not given, so the server default applies (`src/server/serve.cpp:421`: a quarter of the budget):
3,000 tokens in base, 12,000 in rp48.

## 1. Anatomy of a rebuild

### What the logs give

Sources: `summary.json` → `useful_throughput.prefill_by_kind` and `prefill_tokens`; per session
`serve/sN/session.json` → `result.compactions`, `.compact_evaluated`, `.compact_reused`, `.stalls`,
`.budget_grows`; `stats_after.json` → `snapshot_hits`.

| | base | base_r2 | rp48 | rp48_r2 |
|---|---|---|---|---|
| prompt tokens evaluated (`prefill_tokens`) | 377,221 | 371,782 | 264,895 | 237,359 |
| of which "again: compaction rebuild" | 193,793 | 182,350 | 98,890 | 81,376 |
| rebuild share | 51.4 % | 49.0 % | 37.3 % | 34.3 % |
| compactions (sum of sessions) | 35 | 34 | 10 | 9 |
| of which after a stall (`stalls`, see 2) | 14 | 16 | 10 | 9 |
| evaluated per compaction | 5,537 | 5,363 | 9,889 | 9,042 |
| reused per compaction (`compact_reused`) | 2,152 | 2,152 | 2,380 | 2,263 |
| rebuilt context, mean (evaluated + reused) | 7,689 | 7,515 | 12,269 | 11,305 |

Per part of the rebuilt context:

| part | tokens | basis |
|---|---|---|
| system prompt + tool schema | 2,152 at every compaction | measured: `compact_reused / compactions` is exactly 2,152 in all 16 base sessions |
| header + request + activity log (the "stable part", rp48 only) | 877 / 1,003 / 1,406 | measured in the three compactions that reused it (below); otherwise not logged |
| working memory, notes, pinned segments, files list, notice, file pages | not logged | |
| recent activity | not logged; bounded by `keep_recent` × 3 characters (9,000 chars in base, 36,000 in rp48) | code, `agent.cpp:2678` |

Two corrections to the picture in the task description, from the code (`Agent::compact`, `agent.cpp:2598`):

* There are no model-written segment summaries. Everything in a rebuilt context is rendered by the runtime:
  the recent activity is a *digest* (prose cut to 500 characters, call arguments to 90; `Agent::digest`), not
  verbatim turns. A rebuild costs prefill only, never generation.
* In rp48 the file pages are almost certainly empty: the room for them (`agent.cpp:2667`) is
  36,000 − system − 36,000 (`keep_recent`) − ... characters, which is negative. The 9,000–9,900 tokens evaluated per rp48
  compaction are therefore mostly the recent-activity digest, whose limit grew fourfold with the budget. This
  is why rp48 has 3.6 times fewer compactions than base but only 2.0–2.2 times fewer rebuilt tokens.

The split of the remaining ~5,400 (base) and ~9,500 (rp48) tokens per compaction cannot be recovered from the
records. `compact()` already computes it (`pages_`: prefix, working_memory, digest) but only publishes it live.

### Why not more was reused

A rebuilt context is always a new, empty scheduler context (`release` then `create`), and `try_reuse`
(`scheduler.cpp:305`) copies the longest parked snapshot that is an exact token prefix of the new prompt
(hash, then token-by-token comparison). Snapshots are parked only where `cache_prefix` asks:

* base: `cache_prefix = n_sys`. The only snapshot that can match is the shared system prompt: 2,152 tokens,
  every time (`snapshot_hits` 42 = 35 compactions + 7 session starts). The header and the request, which are
  also identical at every compaction (about 280–480 tokens, from `pf_initial` − 2,152), are evaluated again,
  and the first token that can differ comes right after them (notes, files list, working memory: read counts
  and "in view" flags change every time).
* rp48: `cache_prefix = n_sys + n_stable`. The first compaction of a session can only hit the system prompt
  (no snapshot of its stable part exists yet), and every rp48 session had at most two compactions. Of the six
  second compactions, three reused the stable part (rp48 s1 +1,406, s7 +877; rp48_r2 s8 +1,003 tokens above
  2 × 2,152) and three did not (rp48 s3; rp48_r2 s2, s3: `compact_reused` = 4,304 exactly). Total gain of
  `stable_prefix` over both runs: 3,286 tokens, 1.8 % of the 180,266 rebuilt.
* Cause of the three misses: not determinable. Candidates: (a) the pool holds 4 snapshots (LRU) for 8 concurrent
  sessions plus the system prompt, so a session's stable snapshot is likely evicted during the 12+ turns
  to its next compaction; (b) the stable text is tokenized as one string each time, so a token that spans the
  old end of the log and the new line would end the common prefix a few tokens early (the snapshot sits at
  the old end, so any difference before it is a full miss); (c) the log restart at 3/5 of the budget in
  characters (unlikely at 48,000).
* Even a perfect hit is small: the stable part is the request and one line per tool call, about 1,000–1,400
  tokens of an 11,000–12,000-token rebuild. The bulk (digest, working memory) sits behind it and changes.

### Logging needed (one line per compaction, e.g. `ledger/<session>.compactions.jsonl`)

trigger (budget / stall / cutoff), turn number, context length before, budget in force, token counts of
system / stable / working memory / pages / digest / notice, `n_prompt_cached`, length of the snapshot hit and
of the longest common prefix with the previous rebuilt prompt of the session (first differing offset),
parked snapshots and evictions at that moment. About 30 lines in `agent.cpp` and `serve.cpp`.

## 2. Frequency, lengths, growth, and replay for other budgets

Compactions per task (`result.compactions`; base / base_r2 / rp48 / rp48_r2), stalls in brackets:

| task | base | base_r2 | rp48 | rp48_r2 |
|---|---|---|---|---|
| custom-memory-heap-crash | 7 (3) | 5 (3) | 2 (2) | 1 (1) |
| dna-assembly | 7 (1) | 4 (1) | 1 (1) | 2 (2) |
| fix-ocaml-gc | 8 (3) | 8 (5) | 2 (2) | 2 (2) |
| install-windows-3.11 | 3 (2) | 4 (2) | 1 (1) | 1 (1) |
| large-scale-text-editing | 1 (1) | 1 (0) | 0 | 0 |
| mailman | 4 (1) | 5 (2) | 2 (2) | 1 (1) |
| qemu-startup | 2 (1) | 3 (1) | 1 (1) | 0 |
| rstan-to-pystan | 3 (2) | 4 (2) | 1 (1) | 2 (2) |

* **In rp48 every compaction was a stall rebuild** (`compactions` = `stalls` in all 16 sessions): the 48,000
  budget was never reached, and the whole 34–37 % comes from `stall_turns` 12 rebuilding a context that
  was below its budget. In base, 14 and 16 of 35 and 34 compactions are stall rebuilds (a stall also raises the
  budget ×1.5, which is how base sessions end at 18,000–24,000).
* Context length at a compaction is not logged. Budget compactions happen by construction just above the
  budget in force (12,000, 18,000 or 24,000); stall rebuilds at any length.
* Growth between rebuilds (sum of `prompt` + `generated` over `serve/ledger/sN.turns.jsonl`, divided by
  compactions + sessions): base 7,500, base_r2 8,100, rp48 18,000, rp48_r2 18,200 tokens. Per session total
  (what a never-compacted context would hold): median 39,000–40,600, largest 86,513 / 88,050 (fix-ocaml-gc,
  base) and 65,321 / 64,335 (rp48). The turn log does not mark compactions (the turn after one has no
  distinctive record), so per-interval growth is not available; the tool output pending at a compaction is
  folded into the rebuild and missing from these sums.

Replay of the existing layout. Model: each session's logged turns are replayed in order; the context grows by
`prompt` + `generated`; above budget B it is rebuilt to R (the run's mean rebuilt size, 2,152 of it reused);
stall rebuilds as many as logged, spread evenly over the turns since their positions are unknown. Calibration
against the real configuration: 34 / 30 / 10 / 9 compactions (actual 35 / 34 / 10 / 9), share 48.7 / 44.1 /
35.9 / 32.6 % (actual 51.4 / 49.0 / 37.3 / 34.3 %), so the replay reads 2–5 points low.

| replayed share (*replay*) | base logs, R ≈ 7,600 | rp48 logs, R ≈ 11,800 |
|---|---|---|
| B = 16,000, stall rebuilds as logged | 46–47 % | 70–74 % |
| B = 32,000, stall rebuilds as logged | 30 % | 37–42 % |
| B = 64,000, stall rebuilds as logged | 28–30 % | 33–36 % |
| B = 16,000, budget rebuilds only | 40–42 % | 68–73 % |
| B = 32,000, budget rebuilds only | 16 % | 24–31 % |
| B = 64,000, budget rebuilds only | 2.6–2.7 % | 5.1–5.3 % |

Reading: a larger budget alone does not reach 10 %. Stall rebuilds put a floor near 30 % at any budget, and
because `keep_recent` follows the budget, R grows with it (the rp48 column is the more likely one for the
queued cb32 / cb64). Expect cb32 and cb64 to land at roughly 30–40 % unless stalls are rarer there.
At 64,000 one task (fix-ocaml-gc) still crosses the budget.

## 3. Options that keep the existing prefix

Common facts. A snapshot is a copy of a sequence (attention pages copy-on-write, recurrent state and n-gram
keys copied) at the exact position it was evaluated to; it cannot be made after the fact for an earlier
position. Reuse is legal only as "copy the snapshot, append tokens" — never trimming, never patching. All
options below use only that operation, so the recurrent-state rule holds by construction as long as (i) the
continuation is appended to a copy of the snapshot and nothing before it is edited, and (ii) for snapshot
lookups by content, equality is checked token by token (it is, `try_reuse`). Each option needs the existing
test of `docs/CORRECTNESS.md` ("prompt served from a parked snapshot against the uncached run") repeated for
its own sequence: logits after fork + append equal to those of a fresh evaluation of the same tokens.
Per-session snapshots must be pinned, not left in the shared LRU pool of 4.

Replay for the options (*replay*, same model; S = tokens appended per compaction, 2,000–3,000; ranges over the
four logs):

| option | B = 16,000 | B = 24,000 | B = 32,000 | B = 48,000 |
|---|---|---|---|---|
| O1 stall notice appended, full rebuild at budget | — | — | 16–31 % | 6–11 % |
| O3 rollback at budget and at stalls | 28–42 % | 14–25 % | 10–19 % | 10–19 % |
| O1 + O3: notice appended at stalls, rollback at budget | 26–36 % | 10–18 % | 7–11 % | 3–4 % |
| O5 no budget compaction (B ≥ total), stall rebuilds kept | | | | 28–36 % (= table in 2) |

### O1. A stall does not rebuild; its notice is appended (new)

(a) At a stall with the context below budget, append the runtime notice (plus, optionally, the current
working-memory block) as a user message to the live context. No new context, no snapshot. Rebuild only above
budget. (b) About 150 tokens (notice) or 500–1,500 with working memory. (c) See table; on rp48 logs at 48,000 it
removes all 19 logged rebuilds and leaves 2 replayed budget crossings. (d) None: plain append. (e) The stalled
turns stay in view. The stall rebuild exists precisely to remove them ("not worth their place in the
context"), so repetition loops may be broken less often; this is the risk to measure. (f) About 20 lines at
`agent.cpp:3613–3630`, one option flag.

### O2. Append-only layout with incremental archive (extends the existing `stable_prefix`)

(a) Context = system | request | archive A1..Ak | volatile block V (working memory, notes, pins, notice) |
live turns. At compaction k+1: copy the pinned snapshot at the end of Ak, append A(k+1) = digest of the turns
since compaction k (written once, never re-rendered), park and pin the snapshot there, then append the
current V. Earlier digests are never rewritten: this is "summaries appended incrementally". (b) A(k+1) + V.
(c) Not separately replayed: equal to O3 with S = A + V; with V unmeasured, 2,000–4,000 is the plausible range.
(d) Content-addressed reuse: A1..Ak must be re-rendered byte-identically and tokenized piece by piece (not as
one string), or better, the snapshot is addressed by handle and the text is not re-rendered at all. (e) Same
information as today, differently ordered: old digests stay in full instead of being dropped, V is fresh.
Risk: the archive grows without bound; today's restart at "the newer half" is a full re-evaluation.
(f) Medium: 100–150 lines (digest bookkeeping per interval, snapshot pinning in the scheduler).
*Exists* as `stable_prefix` (LEAN / DP2), but its archive is only one line per tool call, the digest and
working memory stay behind it and are rebuilt, and its snapshot is unpinned. Performance here: 3 hits in 6
chances, 1.8 % of rebuilt tokens saved (section 1). `compact_target` < 1 (DP1) exists too; in rp48 it fixed the
target at 12,000 while `keep_recent` filled it.

### O3. Rollback compaction (new)

(a) Keep a pinned snapshot P of the *conversation itself* at a turn boundary (after `<|im_end|>\n`): first
after the request and early exploration, then after each compaction's summary. At compaction: copy P, append
one user message S = [what happened since P: digest of those turns + current working memory + notice], pin
the result as the new P. The tokens before P are the original ones, never re-tokenized, so there is no
equality question at all. (b) S only (2,000–3,000 tokens; today's digest limit is 3,000). (c) See table.
(d) Append to a copy of a snapshot taken at an evaluated position; the snapshot must be taken when the
context is at that position (decide at the boundary, not later). The old context is released only after the
copy. (e) The model keeps its real early turns (request, first exploration, earlier summaries) verbatim and
loses the raw turns since P, as today. Working-memory blocks of earlier compactions stay in view and go stale
(older file versions, "in view" flags): they must be dated ("state at step N; the latest block wins") or kept
out of S. File pages cannot be carried in S without growing the prefix by their size; they are re-read on
demand (watch `rereads`). The prefix grows by S per compaction, so a fixed budget is eventually full of
summaries: at 16,000 the replay needs a full rebuild every 3–5 compactions, at ≥ 24,000 none within 20,000
generated tokens. (f) Medium: 120–200 lines (pinned per-session snapshot handle in the scheduler, fork from
it, S rendering; the fork and checkpoint machinery of `strip_thinking` and the thought fork is the model).

### O4. Hierarchical snapshots at segment boundaries (new, refinement of O2/O3)

(a) Keep pinned snapshots P1 < P2 < ... at every summary boundary. When the prefix is too long, copy an early
Pj and append one coarser summary of everything after it. (b) The coarse summary only. (c) Not needed at
≥ 24,000 for these task lengths (no rebase in replay); matters for long tasks. (d) As O3. (e) Older detail
degrades in steps, as in any hierarchical memory. (f) Small on top of O3 (50–80 lines), but one sequence seat
per pinned snapshot; needs a count limit.

### O5. No budget compaction for short tasks (exists: `context_budget` ≥ expected total)

(a) No rebuild; the context is the conversation. (b) Nothing. (c) Budget rebuilds vanish at 64,000 except in
fix-ocaml-gc; with stall rebuilds unchanged the share stays 28–36 % (rp48 is the measurement of this:
34–37 %). (d) None. (e) Everything stays in view, including dead ends. (f) Zero; cost is in memory and step
time (8 × 64,000 = 512,000 positions would exceed the 465,984-position pool of these runs,
`stats_after.json` `kv_total_positions`, if every task filled its budget; `ms_per_step` was 71.2 / 66.1 in rp48
against 69.4 / 80.3 in base, i.e. no visible step-time penalty at 48,000).
The queued cb32 / cb64 runs measure this option; it only pays together with O1.

## 4. Recommendation: what to test first

**Test 1: O1 on top of a budget that is rarely reached.** Conditions: the T512 configuration with
`context_budget` = `context_budget_max` = 48,000 and `keep_recent` 3,000 explicit, (A) stall rebuild as now,
(B) stall notice appended. Same 8 tasks, 8 concurrent, `token_budget` 20,000, two runs each in reversed order,
start below 70 °C. Measured: rebuild share, compactions by trigger, stalls per session, turns from a stall to
the next file change or new test outcome, repeated calls, solved, solved per GPU-hour, ms per step. Rule fixed
in advance: adopt B if in both runs its rebuild share is ≤ 10 % and solved per GPU-hour is not below A of the
same run and not below cb12 of the queued series. Drop it if stalls per session rise by more than half or the
median turns-to-progress after a stall doubles in both runs (the notice without the cleanup does not unstick
the agent); then stalls go to O3 instead.

**Test 2: O3 (rollback at budget), with O1 for stalls, at budgets 24,000 and 32,000.** This is the case where
the budget is actually reached, i.e. the one that decides long tasks. Conditions: (A) current rebuild,
(B) rollback with S ≤ 3,000 tokens, both at the same fixed budget, otherwise as Test 1. Before any run: the
correctness test (fork from pinned snapshot + S against fresh evaluation of the same tokens) and the
per-compaction log of section 1. Measured in addition: tokens appended per rollback, prefix length over time,
`rereads`, full rebases. Rule: adopt if in both runs the share is ≤ 10 % at 32,000 and ≤ 15 % at 24,000 with
solved per GPU-hour not below A. Drop it if `rereads` or re-read tokens more than double against A (the
file pages it cannot carry were needed), or if the measured S exceeds 4,000 tokens on average (the replay then
gives no gain over O5 + O1).

Not first: O2 (same cost shape as O3 but with content-addressed reuse, the mechanism that missed 3 of 6
times), O4 (only needed for longer tasks), O5 alone (already queued, predicted insufficient).

## 5. Limits

* 8 tasks, two runs per condition; solved counts (4, 2, 4, 3 of 8) carry no information about options.
* The per-part split of a rebuild, the context length at each compaction, the trigger of each compaction in
  base and the cause of the stable-prefix misses are not in the records; statements about them are from the
  code or are bounds.
* The replay freezes the logged turns. A different context changes what the model does (re-reads induced by
  compaction would disappear, stalls would move); stall positions are assumed evenly spread; the pending tool
  output dropped at each compaction is not in the stream; R is held at the run mean and S is assumed. It reads
  2–5 points low against the four real runs.
* Token share is not time share: rebuilds are prefill, cheaper per token than decode but they starve decoders
  when queued (`docs/prefill-amplification.md`). Time effects are for the measurements.
