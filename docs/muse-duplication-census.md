# Muse Glimmer on HOUSHO: census of duplicated computation, memory and I/O between agents

Status 2026-12-25, branch `muse-int`. Sources: the code, and the logs of the real-agent runs already made
(development measurements on 8 tuning tasks, not official scores; hot GPU) and of the synthetic 256-agent replays.
Marks: **MEASURED** (counter or log of a run), **LOG** (estimated by replaying / recombining logs), **THEORETICAL**
(arithmetic from sizes). Nothing here is a new GPU measurement.

Runs used: `muse_p8`, `muse_p16` (budget 12,000); `muse_b32k_p8` (32,000); `muse_stall_A1/A2` (48,000, stall rebuild),
`muse_stall_B1/B2` (48,000, `stall_append`); `muse_p16_b48k_pfx` (16 agents, 48,000, prefix wait); `3j` / `3s`
(256 synthetic agents x 8K without / with `HOUSHO_PREFIX_WAIT`).

## 1. What the existing mechanisms already do (read from the code)

* **Prefix snapshot** (`Scheduler::park_snapshot`, `try_reuse`): a job names `cache_prefix` = n tokens; when its context
  reaches position n a snapshot (a fork: page tables only) is parked, at most `max_snapshots` (4), least recently
  used evicted. A later job on an EMPTY context takes the LONGEST parked snapshot that is a proper prefix of its
  prompt (hash to find, then token-by-token comparison from position 0) by a fork. The agent declares the system
  prompt + tool definitions (2,415 tokens) on every first prompt and every rebuild (`agent.cpp`, `cache_prefix`).
* **Not done by it:** no match against LIVE contexts (two agents with the same 2,800-token first prompt share only the
  2,415 declared tokens); no match at a boundary nobody declared; a context that already holds tokens never takes a
  snapshot; a rebuild reuses nothing of the agent's own earlier K/V beyond the declared prefix.
* **Fork / copy on write** (`KvManager`): a fork shares every page by reference count; the first write into a shared
  page copies that page only (global and local pool separately). With the ring a fork references local pages only
  inside its window; pages wholly behind the window are dropped per sequence (`trim`).
* **Single flight** (`HOUSHO_PREFIX_WAIT`, default off): contexts submitted while the same prefix is being evaluated
  wait for its snapshot instead of evaluating it too.

## 2. Census

### (a) Duplicate prefill of the common prefix at a simultaneous start
| run | first prompts + rebuilds served by the snapshot / not | duplicate evaluations of the common prefix (real runs: 2,415 tokens; the synthetic trace: 2,152 tokens) | share of prompt rows |
|---|---|---|---|
| `muse_p8` (8 agents) MEASURED | 68 / 1 | 0 | 0 % |
| `muse_p16` (16) MEASURED | 118 / 2 | 1 | 0.2 % |
| `muse_b32k_p8` (8) MEASURED | 24 / 5 | 4 (misses after the first; cause not examined: snapshot evicted or simultaneous) | 1.9 % |
| `muse_stall_A1/A2/B1/B2` MEASURED | 17 / 1, 17 / 1, 11 / 1, 11 / 1 | 0 | 0 % |
| `muse_p16_b48k_pfx` (prefix wait) MEASURED | 35 / 1 (1 waited, 1 hit) | 0 | 0 % |
| 256 synthetic agents at once, `3j` MEASURED (its trace declares a 2,152-token prefix) | 0 / 256 | 255 x 2,152 = 548,760 rows | 33 % of 1.67 M |
| the same with the prefix wait, `3s` MEASURED | 255 / 1 | 0 (548,760 rows served) | 158.7 -> 204.7 tok/s |

Harbor starts trials seconds apart, so real load rarely collides; a synchronized start always does. **Eliminated** when
`HOUSHO_PREFIX_WAIT=1`; **remaining** with the default (off).

### (b) Duplicate K/V held by different agents for identical prefixes
* Shared today: the 2,415-token prefix = 37 full pages referenced by every context and the snapshot. MEASURED at the
  end of `muse_stall_A2` (one pool): 37 shared pages, 217 references, 378 MB saved; at the end of
  `muse_p16_b48k_pfx` (ring): global 37 shared pages, 94.6 MB saved; local 12 shared pages, 71.6 MB saved. (End-of-run
  samples; the budget sweep samples `/v1/stats` every 30 s for mean and peak.)
* Per agent the shared prefix is 126 MB of 53,248 B/position: 30 % of an 8K context, 5 % of a 48K one. THEORETICAL.
  256 x 8K: 255 x 33 pages = 28.7 GB not allocated.
* Local pool: a fork references the prefix's local pages only until its window has passed them (about position
  4,500); after that only the snapshot holds them (38 pages, 97 MB, once). Nothing more to share there.
* **Could be shared and is not:** the part of a first prompt after the declared prefix when two agents work on the
  same task (same task text). MEASURED size: 562 tokens per agent on average (`pf_initial`). With 2 attempts per
  task: 8 x 562 = 4.5K tokens = 9 global pages each pair at most - under 0.1 GB in total. THEORETICAL.

### (c) Copies at fork / snapshot restore
* MEASURED copy-on-write page copies per run: 153-246 (8 agents), 340 per pool (16 agents, ring). The declared prefix
  ends at position 2,415 = 37 pages + 47 positions, so each fork copies the one partial page per pool. Bytes: at most
  246 x 3.4 MB = 0.84 GB per 35-minute run, device to device. Time not measured separately; THEORETICAL well under 1 s.
* Host round trips: 0 pages in every real run (no host tier configured). Synthetic host-tier check `3p1`: 222-377
  evictions, 7.1 GB to the host, throughput 64.8 -> 60.4 tok/s (MEASURED there).
* MEASURED, `3z` (512 synthetic agents x 8K, 48 GiB pool + host tier, residency rotation, throttled GPU 97 % of the
  run): 512 / 512 agents finished, 183.5 tok/s wall, but 68,017 evictions, 41.9 GB written to the host once and
  **3,082 GB read back to the device** (1.38 GB/s over 2,233 s): about 14 uploads of every page the 512
  contexts hold (65K pages of 3.4 MB; arithmetic), while a page is written to the host about once: the host copy
  stays valid, the device copy is given up and fetched again at each rotation. The largest transfer item found.
  Time share not separated in that log; the tier A/B (`3zzg`) and a restore-time counter are needed before ranking
  it by GPU time.
* Aligning the declared prefix to a page boundary would remove the copy and cost 47 more prompt rows per fork:
  not worth doing.

### (d) Re-prefill by compaction and by stall rebuilds (MEASURED rows; wall share from the time split)
| run | prompt rows | evaluated again | of them after a stall | rebuilds stall / budget | re-prefill % of wall |
|---|---:|---:|---:|---|---:|
| `muse_p8`, 12,000 | 656,394 | 357,107 (54.4 %) | not split | 16 / 45 | 25.4 |
| `muse_p16`, 12,000 | 1,113,572 | 578,391 (51.9 %) | not split | 25 / 79 | 28 |
| `muse_b32k_p8`, 32,000 | 507,604 | 180,157 (35.5 %) | 99,625 (55 %) | 12 / 9 | 12.4 |
| `muse_stall_A1`, 48,000 | 360,136 | 104,021 (28.9 %) | 72,750 (70 %) | 8 / 2 | 7.2 |
| `muse_stall_A2`, 48,000 | 378,207 | 96,853 (25.6 %) | 68,873 (71 %) | 8 / 2 | 7.8 |
| `muse_stall_B1`, 48,000 + append | 315,162 | 53,780 (17.1 %) | 0 | 0 / 4 | 4.1 |
| `muse_stall_B2`, 48,000 + append | 291,774 | 50,966 (17.5 %) | 0 | 0 / 4 | 4.2 |
| `muse_p16_b48k_pfx`, 16 agents | 684,051 | 193,777 (28.3 %) | 175,574 (91 %) | 19 / 1 | 10.8 |

A rebuild evaluates about 9,700 rows and reuses only the 2,415-token snapshot (`compact_reused` = 2,415 per rebuild;
MEASURED per rebuild in `muse_stall_A2`: stall rebuilds came at context lengths 12K-36K, far below the 48,000
budget, evaluated 5.7K-13.2K rows each and left contexts of 8K-16K; the two budget rebuilds evaluated 12.4K and 15.6K).
At 48,000 the stall rebuild is 70-91 % of all rows evaluated again. **Eliminated:** most budget rebuilds (budget
12,000 -> 48,000). **Remaining:** stall rebuilds (removed by `stall_append`, which the registered 48K comparison did
not carry forward) and the remaining budget rebuilds (4 % of wall).

### (e) Rows of one pass that read the same shared pages (kernel side: branch `muse-spa`)
LOG: every decoding row of a context past its first prompt shares the 37 prefix pages (2,368 positions) with every
other decoding row of the pass: 5-20 % of a 12K-48K context, 26-35 % of an 8K synthetic one; 5-10 decoding rows per
pass in the 8- and 16-agent runs, 86 in the 256-agent replay. Exact counters now exist (`HOUSHO_DUP_CENSUS=1`:
`rows_sharing`, `shared_positions`, `sharing_positions` in `/v1/stats`) and will be read from the next real runs.

### (g) Identical inference requests at the same time
* MEASURED: forks 0, thought forks 0 in every run (mode D). No request repeats a context of another running one
  except the first prompts of two attempts of one task, which are sampled with different seeds
  (`seed = agent id x 7919 + turn`) at temperature 1.0.
* How long two such siblings stay in the same state is NOT in the logs (token sequences are not recorded). Proxy,
  MEASURED from the command traces: two attempts of one task issued 2-61 identical leading commands (16 pairs;
  includes the harness's own prefetch commands). That is duplicated TOOL work (branch `tool-dedup`), not shareable
  K/V: the reasoning text before each command differs.
* Counters added (`same_context`, `same_request`, `same_greedy`) to measure it in the next runs.

## 3. Ranking

| # | duplicate | GPU time (wall) | prefill tokens | K/V bytes | transfers | state |
|---|---|---|---|---|---|---|
| 1 | stall rebuilds | 5-10 % at 48,000 (8-16 agents) MEASURED | 18-26 % of prompt rows | none | none | remaining; append-only step A |
| 2 | budget rebuilds | 25 % at 12,000 -> 2-4 % at 48,000 MEASURED | 17 % of prompt rows at 48,000 | none | none | mostly eliminated by the budget; rest: steps C, D |
| 3 | common prefix at a synchronized start | 33 % of prompt rows synthetic; 0-1.9 % real MEASURED | 548,760 of 1.67 M | 28.7 GB at 256 x 8K THEORETICAL | none | eliminated with `HOUSHO_PREFIX_WAIT` (default off) |
| 4 | same task text in several agents (longest prefix beyond the declared one) | <= 0.7 % of prompt rows THEORETICAL | 562 per extra attempt | < 0.1 GB | none | remaining; small with 2 attempts per task, grows with attempts per task |
| 4b | host-tier restores under rotation (more agents than fit) | not separated yet | none | none | 3,082 GB to the device per 37-minute run MEASURED (`3z`) | remaining; `HOUSHO_AGENT_TIERS` reduces evictions (CPU model: 106 -> 53), GPU A/B queued |
| 5 | partial-page copy at fork | < 1 s per run THEORETICAL | none | none | <= 0.84 GB device copies per run | leave |
| 6 | identical requests | none found beyond #4 | - | - | - | to be counted (`HOUSHO_DUP_CENSUS`) |

Not a duplicate between agents by K/V, but the largest block: tool results are 65-70 % of all prompt rows
(`pf_tool` 244,549-263,210 of 360,136-378,207 at 48,000). Identical commands in sibling attempts suggest part of it
is the same text; K/V cannot be shared (different preceding context), tool execution can (`tool-dedup`).

## 4. Priority list that follows

1. Append-only step A (no rebuild on a stall) under a newly registered rule: the largest remaining duplicate.
2. Single flight on by default once the GPU cases pass (`3zza`, `3zzb`, the grid of the programme).
3. Budget rebuilds: snapshot-branch compaction / external memory (steps C, D) - at most 4 % of wall at 8 agents.
4. Longest-prefix matching against live contexts: only the same-task case exists in the logs (<= 0.7 %); measure
   `fresh_lcp - fresh_reused` with the census switch in the next runs before building anything.
5. Nothing for copy-on-write, host round trips or identical requests until a counter shows a cost.

## 5. What identifies a reusable prefix (the key of snapshot reuse and of the single flight)

K/V of a position is a function of: the model weights, the token sequence from position 0 up to it, the positions,
and the numerical configuration of the engine. In the code:

| item | how it enters the key |
|---|---|
| token sequence from position 0 | hash to find a candidate, then every token compared (`try_reuse`; the waiter against the creator's `pfx_toks`) |
| start position | only contexts that are EMPTY take part: the prefix always starts at position 0 |
| model | one scheduler serves one engine with one model: by construction, not a key field |
| engine numerical switches (`HOUSHO_MUSE_KV_RING`, `HOUSHO_MUSE_GEMM`, `HOUSHO_MUSE_NORM`, `HOUSHO_MUSE_TC_LAYOUT`, workspace size, `HOUSHO_NATIVE_BATCH`) | process-wide, read once at start: the same for every context of the scheduler |
| sampling (temperature, top_p, top_k, seed, repeat penalty), `max_tokens`, stop tokens, reasoning strength | do NOT change K/V of the prompt: sampling acts on logits after the pass; reasoning strength is text inside the system prompt and therefore part of the token sequence |
| batch composition, prefill chunk boundaries | not in the key; that results do not depend on them is what the identity checks measure (replies equal to the uncached run) |
| API client / tenant | NOT in the key today: every session of a server shares snapshots. A scope field is required before a multi-tenant deployment (programme item 3) |

## 6. Prompt layout audit (prefix-aware harness; append-only step B) - numbers recorded, nothing built

**First prompt.** Rendered order (Muse template, `chat_format.cpp`): model line, knowledge cutoff, `Current date`,
runtime instructions, tool definitions, reasoning strength, recipients; then the user turn = the task text, with
nothing of the runtime before it. MEASURED: every session of every run matched the 2,415 system tokens (snapshot
hits 35 / 1, 17 / 1, ...); first prompts are 2,501-2,854 tokens, i.e. 86-439 task tokens, mean prefix share 2,415
of 2,977 = 81 % (16-agent run: 6,571 `pf_initial` rows evaluated against 16 x 2,415 served). The common prefix
already ends exactly where the task-specific text begins; there is no session id, working directory or run id in
the system turn.
* Variable item near the front: the date, about 30 tokens from the start (THEORETICAL from the text). It changes
  once a day: one extra evaluation of 2,415 rows (about 2.5 s) per server per day, plus one per session that
  rebuilds after midnight. Moving it behind the tool definitions would leave the model's own template order; not
  done. `HOUSHO_CHAT_DATE` pins it where needed.
* Sessions with different reasoning strength or tool sets share nothing today although the text is equal up to
  the differing line (the instructions for tool sets; near the end, after the tools, for reasoning strength). No
  such mix occurs in the runs; a reasoning-strength comparison run one setting per server start.

**Rebuilt prompt** (`Agent::compact`): system prompt + tools | header, request, activity log (declared prefix with
`stable_prefix`) | earlier requests, notes, pins, files, notice, working memory, file pages, recent activity. Fixed
text is already first. MEASURED over the 6 runs with `stable_prefix` (69 rebuilds, 679,554 rows evaluated again):
the first rebuild of a session can only hit the system prompt (39 rebuilds); of 30 later rebuilds 10 reused the
stable part, 1,534 tokens each on average, 15,341 in all = 2.3 % of the rebuilt rows, 0.6 % of all prompt rows
(2.54 M). At a 100 % hit rate (16 snapshots instead of 4, token-boundary fix): 46K rows, **1.8 % of prompt rows**
(LOG). Below the registered 2 % threshold: nothing built. The earlier analysis on the old model
(`docs/compaction-without-rebuild.md`) found the same order of size (1.8 %).

## 7. Tool output (branch `tool-dedup`, merged; its study: `docs/tool-dedup-study.md`)

Tool results are 90.9 % of NEW prefill and 60.5 % of all evaluated prompt rows in the Muse runs (about 17-20 % of
run wall, MEASURED there); a 1,024-token stub would remove 34.4 % of prompt rows (ESTIMATED BY LOG REPLAY, before
follow-up reads). Prototype `output_ref` (default off) is judged only by its own registered A/B, queued after the
budget sweep and append-only step A. Relevant to the append-only work: 183 of 184 byte-identical repeated tool
calls inside a session came after a compaction had removed the earlier result - a rebuild costs repeated tool work
as well as repeated prefill.

## 8. Automatic prefix sharing: what a new context gets today (read from `src/scheduler/scheduler.cpp`, 2026-12-25)

| the new prompt shares a long prefix with | what happens today | how it is matched |
|---|---|---|
| (a) a parked snapshot | reused, if the WHOLE snapshot is a proper prefix of the prompt, the context is empty, and the scope is equal: the longest such snapshot is copied in (page tables, copy on write), the rest is evaluated | rolling 64-bit hash of the prompt at the snapshot's length, then every token compared (`try_reuse`) |
| (b) a live context of another agent | nothing. A context is only shared by an explicit fork (`create(parent)`) | - |
| (c) a context that is still being prefilled | with `HOUSHO_PREFIX_WAIT=1`: held until the other context parks the snapshot, IF both declared the same boundary (`cache_prefix`) and the tokens up to it are equal and the scope is equal; otherwise evaluated in parallel | hash of the declared prefix + its length, then every token compared once per creator |

Snapshots exist only where a job DECLARED a boundary (`GenParams::cache_prefix`; the agent runtime declares the
system prompt, `chat/completions` the previous request's rendering). One boundary per job. A partial overlap with a
snapshot (the prompt leaves the snapshot's tokens before its end) gives nothing, although the K/V up to the
divergence would be valid: the engine has `copy_seq` for whole sequences only, a truncated copy would be new code.

Missing, with the measurement that decides each:

| gap | evidence | decision |
|---|---|---|
| scope / tenant in the key | none needed: a correctness boundary | BUILT (`Scheduler::set_scope`, `HOUSHO_SHARE_SCOPE` = client (default) / session / server; session option `share_scope`, else the Authorization header, else the common scope of anonymous clients; forks inherit). Test: `prefix_wait_test` case scope (one evaluation per scope, `scope_denied` counted) |
| several declared boundaries per job (levels) | three-level GPU cell (`results/coop/README.md`): one boundary evaluates 30,840 rows and takes 47.0 s where fork-of-fork needs 20,600 rows and 37.9 s (levels 1+2 built once per group); real-agent runs: every prompt has ONE common level (system prompt), 0-1.9 % of rows | measured in the three-level GPU cell; built only if a real workload has two levels |
| undeclared boundaries / live contexts (b) | census `fresh_lcp - fresh_reused` in real-agent runs (tokens a fresh context shared with any live or parked sequence but did not reuse) | read from the queued real-agent runs; < 2 % of prompt rows = not built (rule of section 6) |
| partial overlap with a snapshot | same counter | same rule |
| common beginning of prefixes declared separately (the cooperative gap: `auto` 29,854 rows against fork-of-fork 19,455) | the gap is the levels above the declared boundary, built once per group: 2 x (2,048 + 8,192) - 10,240 = 10,240 rows + chat framing | BUILT behind `HOUSHO_PREFIX_AUTO_LCP` (default off, 46f2b67). No new table: the in-flight table is searched for a creator in the same scope whose prefix begins with the same tokens (>= `HOUSHO_PREFIX_AUTO_MIN`, 512) and has not passed that point; that creator parks one more snapshot there, the held context starts from it and stays the creator of its own prefix. Bounded by the creator's progress like every wait; never held for a creator past the point. Scripted engine (rows only, MEASURED on CPU): centre cell 19,455 = fork-of-fork; 16 groups under 4: 85,855 = fork-of-fork (plain auto 168,112); depth 8 binary 83,614 against 81,663; 32 groups under 4: 93,246 against 91,039 (plain auto 274,144); replies equal in all. The 2,207-row remainder in two shapes (one more evaluation of the first level) is not explained (hypothesis: snapshot eviction, 16 kept). GPU: slot `3zzbf2b`. Not covered: prompts with no declared boundary, live contexts past the common point. |

Model, positions and K/V-affecting settings: one server holds one model with one K/V format and one window setting,
and a snapshot is a token sequence from position 0, so those match by construction; sampling parameters do not affect
K/V. Section 5 lists the key.
