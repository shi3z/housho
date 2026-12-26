# Tool single-flight, repeated reads and large tool output: census, verdicts, one default-off prototype

Status 2026-12-25, branch `tool-dedup`. Log analysis and CPU work only; no model was run, no GPU used, no verifier output read. Every number carries its status: **MEASURED** (read from the logs), **ESTIMATED** (log replay or arithmetic over measured
numbers; the trajectory is assumed unchanged). Scripts: `scripts/tool_dedup_census.py`, `scripts/tool_dedup_report.py`; aggregates (counts, seconds, tokens, tool names, command classes only) in `results/tool-dedup/*.census.json`, every table and
per-run row in `results/tool-dedup/tables.md`.

Run sets (all Terminal-Bench pilot tasks through Harbor, one container per trial, development runs):

| set | runs | sessions | what |
|---|---|---:|---|
| `muse` | `muse_p8`, `muse_b32k_p8`, `muse_p16`, `muse_p16_b48k_pfx`, `muse_stall_A1/B1/B2/A2` (`results/muse-int/`) | 80 | Muse Glimmer, mode D, 8 or 16 agents, budgets 12,000-48,000 |
| `old_load` | `load_{default,switches}_p{1,8,16,32}` (`dev_load_switches/`) | 106 | old model, mode D |
| `old_forks` | `pilot_think_AIR`, `_r2`, `_tok20k`, `AIRP`, `AIRI`, `_r2`, `_tok20k`, `hang_AIRS_gdb1` | 59 | old model, thought forks: branches of ONE session in one container |

## 1. How a tool call is executed today (code)

- Every command leaves the server in one place: the relay lambda of `src/server/serve.cpp` (`relay`, one per session; queued for the harness, answered by `POST /result`), executed by `execute()` of `benchmarks/harness/housho_harbor.py`
  (`environment.exec`, fixed working directory, last 200,000 bytes). The session's `trace` records each one.
- Not only the model's `run` goes through it. The runtime's own file layer does too (`src/agent/agent.cpp`: `fs_read` = `test -f P && head -c ...`, `fs_stamp` = `stat -c '%s %Y'`, `fs_list`, `fs_write`, branch copies). In the `muse` set 3,115 of
  5,244 relay calls (59 %) are this file layer (stamps 1,517, reads 1,220), not `run` commands (MEASURED).
- Existing protection against repeats: the same call with the same arguments while nothing changed is refused with a pointer to the earlier result (`recent_calls_`, cleared by any `run` or write); results over 6,000 bytes are cut to 4,000 head +
  2,000 tail bytes with the whole text archived at `#N` in the session's own memory store.
- Sharing between agents today: sessions never share anything (one container, one relay, one archive each). Inside one session, thought-fork branches run in the same container, each in its own copy of the workspace
  (`/tmp/housho-branches/<session>/<k>`), or in a sandbox of its own with `branch_isolation`.

## 2. Duplication census (owner's item 6)

"Read-only" = every part of the command is on the strict allowlist of `readonly_class()` (fixed list of programs and flags; no redirection except to `/dev/null`, no substitution, no variable except six fixed ones, no program by path, no `/proc`
`/sys` `/dev`, no `date`/`ps`; `sed` only `-n 'Np'` and plain `s`; everything else is side-effecting or unknown). Relay outputs are compared by exit code, byte length and first 2,000 bytes (PROXY); model-level outputs byte for byte.

| MEASURED | `muse` | `old_load` | `old_forks` |
|---|---:|---:|---:|
| relay calls / tool seconds | 5,244 / 9,407 | 5,602 / 12,361 | 7,927 / 5,015 |
| tool seconds, share of agent wall (sum over sessions) | 7.6 % | 6.6 % | 4.8 % |
| read-only: calls (share) / seconds (share of tool seconds) | 3,398 (64.8 %) / 265 (2.8 %) | 3,239 (57.8 %) / 398 (3.2 %) | 4,906 (61.9 %) / 447 (8.9 %) |
| side-effecting or unknown: calls / seconds | 1,846 / 9,143 | 2,363 / 11,963 | 3,021 / 4,568 |
| relay repeats in a session, read-only, same output: calls / seconds | 2,033 / 152 | 1,154 / 122 | 1,023 / 91 |
| ... read-only, different output (state had changed) | 145 | 236 | 132 |
| ... side-effecting, same / different output (never shareable) | 40 / 6 | 112 / 13 | 184 / 39 |
| ... written by the runtime / by the model | 2,212 / 12 | 1,480 / 35 | 1,345 / 33 |
| two calls of one session overlapping in time (any pair) | 0 | 0 | 949 |
| model calls (tool + arguments) | 3,141 | 4,214 | 6,107 |
| model repeats in a session: all / byte-identical output | 213 / 184 | 50 / 18 | 26 / 16 |
| ... identical AND the earlier result still in the context | 1 (a write) | not known (no compaction log) | not known |
| ... identical after a compaction removed the earlier result | 183 (192,629 tokens) | - | - |
| refused by the runtime as a repeat | 1 | 0 | 0 |

- A session is sequential: with one agent per session nothing overlaps, so in-flight coalescing has nothing to coalesce in the benchmark setting (0 simultaneous pairs in 186 sessions, MEASURED).
- The model almost never repeats a command string (12 of 2,129 `run` calls in `muse`). Repeats are the runtime's stamps and file reads, 0.07 s each.
- 183 of the 184 identical model repeats in `muse` are reads made again after a compaction had removed the first result (the runtime's own `rereads` counter: 168). They are page faults, not waste: the text is not in the context.

**Across agents of a run** (MEASURED; every trial has its own container, so none of this may be shared):

| | `muse` | `old_load` |
|---|---:|---:|
| relay calls whose string another session also issued / with the same output | 1,015 / 870 | 1,354 / 1,167 |
| ... read-only and same output: calls / seconds / overlapping in time | 818 / 59 / 141 | 961 / 100 / 360 |
| model calls another session also made / same complete output / tokens of those | 261 / 208 / 236,199 | 680 / 616 / 494,044 |
| ... of them between two attempts of the SAME task | 235 | 680 |

All of it comes from the runs that execute each of the 8 tasks more than once (16- and 32-agent runs): two attempts of one task read the same files of the same image. In the six 8-agent `muse` runs (48 sessions, 8 different tasks) there are 4-7
string matches per run and **0 with the same output** (they are listings of the workspace root). Between different tasks an identical string is not an identical result; between attempts of one task it often is, and sharing it would let one attempt's
environment state reach another. By form (`muse`, same output): stamps 458, file reads 304, model commands 81 (16 of them environment probes such as `pwd`, `ls`, `--version`), listings 20, writes 7.

## 3. Is tool single-flight worth building?

Policy replayed over the logs (ESTIMATED; reference model `DedupPolicy`, key = sandbox, permission scope, working directory, environment, command; any command not on the allowlist bumps the sandbox's generation when it starts):

| scope | hits (TTL 2 s / 30 s / none) | tool seconds saved (TTL none) | of tool seconds | of agent wall | coalesced in flight | hits whose output differed |
|---|---|---:|---:|---:|---:|---:|
| (i) one session, benchmark, `muse` | 591 / 749 / 1,118 | 83.1 | 0.9 % | 0.07 % | 0 | 0 |
| (i) one session, benchmark, `old_load` | 192 / 271 / 504 | 37.9 | 0.3 % | 0.02 % | 0 | 0 |
| (i) across trial containers | not legitimate | - | - | - | - | - |
| (ii) one session with forks, same branch (`old_forks`) | 199 / 289 / 374 | 29.3 | 0.6 % | 0.03 % | 9-11 | 0 |
| (ii) siblings of one fork, see below | 1,020 (upper bound) | 102 | 2.0 % | 0.10 % | 36 | - |

Siblings (`old_forks`, MEASURED: 34 sessions with forks, 198 forks, 5,069 branch calls, 2,666 s): 1,047 calls repeat a sibling's command (branch path normalised), 1,020 of them read-only with the same output (102 s); 933 of those are the runtime's
stamps and file reads. Only 686 (58 s) come before the first side-effecting command of both branches and only 336 (25 s) before the first side-effecting command of ANY sibling, which is the condition that holds strictly, because all branches share
one container outside their workspace copies. 36 overlap in time.

**GPU rows saved: 0 in every scope.** A shared execution still returns its result to each caller, and each caller evaluates it in its own context (siblings have diverged by the time they call). Rows are saved only when a result is not shown again,
which is sections 4-6, not single-flight.

**Verdict: not built.** The upper bound is 0.07 % of agent wall in the benchmark setting and 0.10 % (strictly 0.02 %) among fork siblings, with no GPU effect; 91-97 % of tool seconds are side-effecting commands (builds, tests, installs, sleeps) that
must never be shared. The census and the policy model stay as tools: if a workload with shared workspaces and slow read-only tools appears (remote document fetches, API reads: none in these logs), re-run them.

Design sketch, should that happen (not implemented): in the relay of `serve.cpp`, one table per session (so nothing can cross sessions or permission scopes by construction); key = (sandbox number, permission scope, working directory, environment
digest, exact command string); only allowlisted forms are looked up or stored; a generation counter per sandbox bumped at the START of every non-allowlisted command and every sandbox operation (create, adopt, drop); a waiter joins a running call only
at the same generation; a result is stored only if the generation did not move while it ran; TTL of seconds because a background process can change files without a command; counters (hits, coalesced, invalidations, seconds and bytes saved) in
`/v1/stats`. The reference model and its negative cases (same string with another working directory, sandbox, permission scope or environment; write between two reads; non-allowlisted command never cached; write during a running read) are
`tests/tool_dedup_policy_test.py`.

## 4. Repeated reads: diff or "unchanged" instead of the content (owner's added item)

Rule assumed: a diff or "unchanged" may only refer to an earlier output that is verifiably still in the agent's context, i.e. no compaction, budget rebuild or stall rebuild between the two calls (events of the session log).

| `muse`, MEASURED unless marked | reads | tokens |
|---|---:|---:|
| `read_file` calls | 680 | 730,907 |
| ... same path as an earlier read, any range (mostly the next page of a file) | 476 | - |
| ... same path AND same range as an earlier read | 192 | 194,718 |
| ....... identical content, earlier output gone from the context | 178 | 184,476 |
| ....... changed content, earlier output gone | 13 | 9,842 |
| ....... identical content, earlier output still in the context | 0 | 0 |
| ....... changed content, earlier output still in the context | 1 | 400 |
| read-only `run` repeated with the same string (559 such calls in all) | 1 (earlier output gone) | 1,325 |
| prompt tokens a diff / "unchanged" reply would have saved (ESTIMATED) | - | **320** of 2,613,734 |

`old_load` / `old_forks` have no compaction log: upper bounds if every earlier output were still in the context are 30,075 and 21,402 tokens (1.5 % and 0.7 % of result prefill; ESTIMATED). **Verdict: not built.** The case the idea targets (same read,
earlier text still in view) is already answered by the runtime's refusal and by the file pages that stay in view; what remains are re-reads after a compaction, where the content must be sent again in full. Larger budgets (48,000) make fewer
compactions, so the in-context case could grow: the census reports it per run.

## 5. Tool-output tokens as fed to the model

Tokens of each result as shown (after the 6,000-byte cut), counted with the runtime's tokenizer on the CPU (exact per call); the totals attributed by the server's ledger are MEASURED.

| | `muse` | `old_load` | `old_forks` |
|---|---:|---:|---:|
| results | 3,141 | 4,214 | 6,107 |
| tokens per result p50 / p90 / p99 / max | 899 / 1,873 / 2,806 / 5,712 | 276 / 1,517 / 2,226 / 4,459 | 330 / 1,607 / 2,418 / 4,859 |
| result tokens evaluated as new prefill (ledger) | 2,613,734 | 2,048,071 | 3,117,823 |
| ... share of new prefill / of ALL evaluated prompt rows | 90.9 % / 60.5 % | 86.7 % / 50.4 % | 77.2 % / 56.8 % |
| ... GPU time at 1.06-1.21 ms per row; share of the sum of run walls (ESTIMATED) | 2,771-3,163 s; 17-20 % | 2,171-2,478 s; 11-13 % | 3,305-3,773 s; 15-17 % |
| largest 1 % / 10 % of results: share of result tokens | 3.5 % / 24.6 % | 5.3 % / 33.8 % | 5.4 % / 33.6 % |
| results of 1,025-2,048 tokens: calls / share of result tokens | 1,220 / 61.4 % | 818 / 51.6 % | 1,293 / 51.7 % |
| results over 2,048 tokens: calls / share | 205 / 17.4 % | 60 / 7.0 % | 169 / 11.9 % |
| cut by the 6,000-byte limit | 844 (26.9 %) | 290 (6.9 %) | 446 (7.3 %) |
| results over 1,024 tokens followed within 8 calls by a narrowing read of the same target | 486 of 1,404 (34.6 %) | 279 of 838 (33.3 %) | 514 of 1,428 (36.0 %) |
| `mem_read` calls in the whole set (the only way back to a cut output) | 38 | 122 | 306 |

- The sum of the per-call tokens (2,950,010 in `muse`) is 13 % above the ledger figure: results pending at a rebuild enter as a digest line and are not evaluated in full. Replay savings below are scaled by that ratio (0.886).
- There is no heavy tail to cut: the 6,000-byte limit already caps a result near 2,800 tokens (the 5,700-token results are dense text, hex, numbers). The top 1 % holds 3.5 %. The volume is the middle: results of 1,025-2,048 tokens are 39 % of the
  calls and 61 % of the tokens. Muse writes commands with larger output than the old model (p50 899 against 276); 27 % of its results hit the cut.
- By class (`muse`, tokens): file reads 39 %, other commands 25 %, ls / grep / find 18 %, builds 10 %, installs 4 %.
- One third of the large outputs are followed by a narrowing read (grep, head, tail, `sed -n`, an offset) of the same target with less than half the output: evidence that a part was what was needed. It is a proxy: it does not show that the other two
  thirds were needed in full, and a model can use text without issuing a follow-up.

## 6. Output by reference: replay and prototype

Replay (ARITHMETIC, `muse`; a result over the threshold is replaced by the stub: exit status, size, first 10 and last 15 lines, up to 8 lines that look like errors, a handle; follow-up reads NOT charged):

| threshold (tokens) | scope | results replaced | prompt rows less | of evaluated prompt rows | GPU s at 1.06-1.21 ms | of run wall |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | all tools | 1,404 | 1,486,004 | 34.4 % | 1,575-1,798 | 9.8-11.2 % |
| 1,024 | without `read_file` | 983 | 1,069,343 | 24.8 % | 1,134-1,294 | 7.1-8.0 % |
| 1,500 | all tools | 713 | 938,350 | 21.7 % | 995-1,135 | 6.2-7.1 % |
| 1,500 | without `read_file` | 567 | 763,776 | 17.7 % | 810-924 | 5.0-5.7 % |
| 2,048 | all tools | 197 | 339,813 | 7.9 % | 360-411 | 2.2-2.6 % |

These are upper bounds: every follow-up read costs a turn (generated tokens cost about 7 prompt rows each on the old model, `docs/tool-output-virtualization.md` section 3), and less new prefill also delays compactions (not counted). Unlike sections 3
and 4 the bound is not trivial, so a prototype exists, **default off**:

- Switch: session option `"output_ref": true` (or `HOUSHO_TOOL_OUTPUT_REF=1` as the server default); `"output_ref_chars"` (default 3,000 bytes, roughly 1,000-1,400 Muse tokens); `"output_ref_files": true` to include `read_file` results, which are
  excluded by default because `read_file` can already page (offset, limit).
- A result over the limit is shown as the stub above with `ref #N`; the complete text is where it already was: the session's own memory archive. Two tools are declared only when the switch is on: `out_read(ref, line, count)` (at most 200 lines) and
  `out_grep(ref, text)` (plain text, case-insensitive, 40 lines). A ref that is not a tool output of this session's archive is refused; another session has another archive and cannot address it.
- Counters in the session result (`/v1/sessions/<id>`, `housho_session.json`): `out_refs`, `out_ref_hidden_chars`, `out_ref_reads`. Code: `src/agent/agent.cpp` (`ref_stub`, the two tools), `include/housho/agent.h`, `src/server/serve.cpp`.
- CPU tests: `tests/output_ref_test.cpp` on the scripted engine, 20 checks, pass with the Muse and the old model's tokenizer and syntax (off: old cut, tools not declared, call refused; on: stub, range from the hidden middle, grep, refusals, short
  result unchanged, counters; `read_file` excluded by default; a second session cannot read the first one's output). With the switch off the prompts are byte-identical: `agent_prompt_golden` IDENTICAL for both model families.
  `tests/tool_dedup_policy_test.py` passes.

## 7. A/B protocol for output by reference (registered 2026-12-25, before any run; not run by the author)

The switch changes what the model sees, so adoption needs task success, not token counts.

- Conditions: **A** switch off; **B** `"output_ref": true, "output_ref_chars": 3000` (file reads excluded). Everything else as the stall pairs of `docs/muse-stall-append-protocol.md`: one binary, Muse Glimmer, official sampling, mode D, 8 pilot
  tasks, 8 concurrent, `token_budget` 20,000, `context_budget` 48,000, `compact_target` 0.25, `stable_prefix`, server `--prefill-chunk 1024`, start below 70 C. Official task definitions, limits and verifiers unchanged; only Harbor's reward per trial
  is used, no verifier output is opened; no per-task tuning.
- Order A1 B1 B2 A2 (`scripts/gpu_slot/dedup/10`-`13`, one slot each, 3,240 s limit). A fifth run **C** (`14`, with `output_ref_files`) only after the rule below was evaluated; it is reported separately.
- Reported per run: solved of 8 by task; evaluated prompt rows (new, again), result tokens (`pf_tool`); generated tokens; tokens/s over wall; solved per GPU-hour; turns and tool calls per session; `out_refs`, `out_ref_reads`, hidden bytes; sessions
  ended by token budget / time limit; temperature and clock.
- **Rule fixed in advance.** B is taken forward (to a 16-agent pair and a larger task set, not to the default) only if in BOTH pairs (1) solved of 8 in B is not below A of the same pair, (2) new-prefill rows per session in B are at least 15 % below
  A, and (3) generated tokens per solved task in B are not more than 10 % above A. B is dropped if in either pair it solves fewer tasks than A by 2 or more, or if `out_ref_reads` / `out_refs` exceeds 1.0 (the model reads back more than it was
  spared). Otherwise: undecided, no adoption.
- **Changes noted before the first run (2026-12-25, integration on `muse-int`; both arms alike, the rule unchanged).**
  (1) KV ring: the scripts no longer set `HOUSHO_MUSE_KV_RING=0`; all four runs use the ring default (on), the same
  engine configuration as the budget sweep and the append-only runs (coordinator's decision). (2) `context_budget`
  = `context_budget_max` is the budget chosen by the sweep's registered rule (`docs/muse-context-budget-protocol.md`);
  48,000 if that is the choice. (3) Binary: `housho-serve` of `muse-int` with this branch merged (sha256 per run).
- Known limits, stated before any run: the four stall runs solved the same 4 tasks each, so 8 tasks cannot show a loss of one task in three (two pairs can only reject a large loss); the default cannot change on this evidence. A solved-rate claim
  needs the full task set with at least 3 attempts per task and a paired test per task.

## 8. Not verified

- No run with the switch on a real model: the stub's effect on Muse's behaviour, the read-back rate and task success are unknown. The replay threshold is in tokens, the switch's in bytes; the stub's error-line list is a word list, the replay's a
  regex: the prototype's saving may differ from the table of section 6.
- Relay output identity is a proxy (length + first 2,000 bytes). "0 hits with a different output" therefore does not prove that the generation rule is safe against background processes.
- "Still in the context" uses compaction events only; a result still pending when a rebuild happens is counted as gone (conservative). The old model's sets have no such events.
- The allowlist is strict by construction, not proven: e.g. `cat` updates access times, a `PATH` entry can shadow a program name. Document fetches and read-only API calls do not occur in these logs; nothing is known about them.
- `old_forks` is the old model; no Muse run with thought forks exists, so scope (ii) is not measured for Muse.
- GPU cost uses the fitted 1.06-1.21 ms per prompt row (hot, trace replay); real-agent runs measured 1.4-1.9 ms per charged row (status document, section 5), which would raise every GPU-seconds figure here by roughly 20-80 %.


## 9. Tool output over time in one agent: measured upper bound (2026-12-26, before building anything)

Owner's priority (fourth set, 2026-12-26): prefill is about half of the real load; deduplicate tool output over
time first. Census of what a tool result shows the model against what the SAME agent was shown before, from three
finished development runs on `muse-int` (16 agents single flight off, 16 agents on, 8 agents off;
`scripts/tool_overlap_census.py`, aggregates only, tokens ESTIMATED as bytes / 3). "In context" = no compaction
(budget or stall rebuild) lies between the two showings; after a compaction the earlier copy is gone and nothing
may be assumed available.

| share of shown tool tokens | 16 agents off | 16 agents on | 8 agents off |
|---|---|---|---|
| shown tool tokens | 504,790 | 501,539 | 273,810 |
| whole result identical to an earlier one, still in context | 0.0 % | 0.0 % | 0.0 % |
| whole result identical, earlier copy removed by a compaction | 1.6 % | 3.1 % | 1.9 % |
| line shown before, still in context | 9.7 % | 10.3 % | 8.1 % |
| - of it in runs of >= 8 consecutive such lines (what a "lines as in result N" reference could reach) | 6.3 % | 6.8 % | 4.2 % |
| line shown before, earlier copy removed by a compaction | 11.5 % | 12.9 % | 16.2 % |
| line repeated inside one result | 5.5 % | 4.0 % | 4.8 % |
| - of it consecutive identical lines (lossless folding) | 0.2 % | 0.1 % | 0.2 % |
| short lines (< 12 bytes) | 2.8 % | 2.8 % | 2.9 % |
| first time | 68.9 % | 66.9 % | 66.1 % |

By kind of call (16 agents off, tokens): file reads 126,293 (first time 61,003; shown before and still in context
16,233; shown before a compaction 30,495 + 8,176 whole results); read-only commands 145,170 (first time 105,322);
side-effecting commands 224,254 (first time 180,494; these always run, only what is shown could be folded).

Reading (ARITHMETIC on the measured shares; tool results are 66 % of evaluated prompt rows and new prompt rows are
36.4 % of the wall in the 16-agent off run):

- A re-run of the same command or a re-read of an unchanged file while the earlier result is still in the context
  does not occur (0 results in 1,351). The repeats that exist (1.6-3.1 %) all follow a compaction: they are a cost
  of compaction, not something a cache may answer with "unchanged".
- The safe upper bound of deduplication over time - block references to results still in the context plus
  lossless folding - is 4.4-6.9 % of tool tokens = about 3-4.5 % of prompt rows = about 1.5-2.5 % of the wall,
  before the cost of the reference text and of any follow-up read. NOT BUILT: below the 5 % line, with a risk to
  solving ability (the model has to find the referred lines).
- 13-18 % of tool tokens show again what a compaction removed, and compaction rebuilds are 24.9-30.4 % of prompt
  rows (target < 5 %). The larger terms are therefore (a) compaction itself (append-only step A, budget sweep) and
  (b) the size of results: results of 1,025-2,048 tokens are 78 % of tool tokens, the registered
  output-by-reference prototype (section 6: 34.4 % of prompt rows by replay). Their registered A/B runs were moved
  forward in the queue (slots `3zzbf2d1`-`3zzbf2d8`), solved count as the guard.

Two effects, kept in separate columns from here on (16-agent pair 1, MEASURED rows):

| | single flight off | single flight on |
|---|---|---|
| prompt rows evaluated | 655,841 | 630,641 |
| rows not evaluated: start from a parked prefix snapshot (initial prefix sharing) | 74,009 | 77,214 |
| rows not evaluated: tool-output reduction (none active in these runs) | 0 | 0 |
| rows evaluated again after compaction (share; target < 5 %) | 199,565 (30.4 %) | 157,254 (24.9 %) |

The 3,205-row difference in snapshot starts is inside run-to-run variation (unseeded sampling, one pair): in
independent real agents the common prefix is one system prompt, already served by the parked snapshot with single
flight off. The large factors of the cooperative workload (15.8x on the three-level cell) come from prefixes of
10K-14K tokens shared by every worker and do not carry over to this load.

## 10. Output-by-reference A/B: run log (kept current as the runs finish)

| run | status | note |
|---|---|---|
| A1 (`muse_outref_A1`, 2026-12-26 21:17, slot `3zzbf2d1`) | FAILED RUN, recorded, not in any arm mean | all 8 agents had ended after 30 min (per-trial records exist: 3 trials with reward 1, 3 agent time-outs); then the harness stayed in the verifier phase of one task (`mailman`, after its agent time-out) for 1,432 s until the script's 3,240 s limit interrupted it. `stats_after.json` was never written, so the job-level columns (wall, GPU busy time, prompt rows by kind, tok/s, solved per GPU-hour) are blank - not 0, and not filled in from per-trial data |
| A1b (`muse_outref_A1b`, 2026-12-27 01:21, slot `3zzbf2d4a`) | complete | RE-RUN of A1 under the same registered conditions (same binary, options, limit), because A1 has no job-level counters. The limit was not lengthened. It takes A1's place in pair 1 |
| B1, B2, A2 (2026-12-26 22:41, 23:50, 2026-12-27 00:52; slots `3zzbf2d2`-`3zzbf2d4`) | complete | order as run: A1 (failed), B1, B2, A2, A1b |

Result (DEVELOPMENT measurements on 8 pilot tasks, 8 agents, not official scores; logs in
`results/muse-int/slot_logs/`). Tool-output effect and prefix-sharing effect in separate columns:

| run | arm | solved of 8 | agent time-outs | generated | generated / solved | prompt rows evaluated | new rows / session | rows evaluated again | rows not evaluated: snapshot start (prefix sharing) | outputs replaced / read back / bytes hidden (tool-output reduction) | tool calls | wall s | tok/s wall | solved / GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 (failed run) | off | | | | | | | | | | | | | |
| A1b | off | 5 | 2 | 109,772 | 21,954 | 367,983 | 30,826 | 116,948 (31.8 %) | 49,635 | 0 / 0 / 0 | 293 | 1,836 | 59.8 | 13.45 |
| B1 | on | 4 | 2 | 119,787 | 29,947 | 386,033 | 30,536 | 135,969 (35.2 %) | 62,357 | 97 / 51 / 613,920 | 388 | 2,030 | 59.0 | 10.60 |
| B2 | on | 3 | 2 | 131,085 | 43,695 | 484,645 | 35,445 | 194,799 (40.2 %) | 52,728 | 91 / 44 / 658,196 | 426 | 1,874 | 70.0 | 8.12 |
| A2 | off | 5 | 2 | 109,386 | 21,877 | 350,394 | 32,136 | 88,681 (25.3 %) | 36,009 | 0 / 0 / 0 | 297 | 1,728 | 63.3 | 14.25 |

The registered rule (section 7), applied as written:

| | pair 1 (A1b, B1) | pair 2 (A2, B2) |
|---|---|---|
| (1) solved in B not below A | 4 against 5: NOT met | 3 against 5: NOT met |
| (2) new-prefill rows per session at least 15 % below A | -0.9 %: NOT met | +10.3 % (more): NOT met |
| (3) generated tokens per solved task not more than 10 % above A | +36 %: NOT met | +100 %: NOT met |
| drop: B solves fewer than A by 2 or more | no (1 fewer) | YES (2 fewer) |
| drop: read back / replaced above 1.0 | 0.53 | 0.48 |

**Output by reference is DROPPED by the registered rule** (pair 2: two tasks fewer). Run C (`output_ref_files`)
is not run. What the counters show: 614-658 KB of tool output were hidden per run, and about half of the replaced
outputs were read back; the sessions then made 31-45 % more tool calls (388 and 426 against 293 and 297) and
generated 9-20 % more tokens, so new prompt rows per session did not fall and the rows evaluated again rose
(35-40 % against 25-32 %). The reduction is spent on finding the hidden content again. Limits as registered: 8
tasks, two pairs, unseeded sampling - this rejects the prototype in this form, it does not measure a solved rate;
pair 1 uses the re-run A1b. The re-prefill share is 25-40 % in these runs against the < 5 % target.

OPEN ISSUE, unresolved: verifier phase of `mailman` that does not end. Read from the harness's own records only
(`result.json` phase times, `job.log`; no verifier file opened): in 15 other `mailman` trials of 2026-12-25/26 the
verifier phase took 15-36 s, with or without an agent time-out; in A1 it ran 1,432 s inside the harness's
`_verify_with_timeout` and was cancelled from outside. What the verifier was waiting for is inside the verifier
or in the state the agent left in the container, and is not known. One occurrence in 16.
Separately explained: the "304 s after the last step" of single-flight run off 3 is the verifier phase of
`fix-ocaml-gc`, which took 293-357 s in all 14 trials where that task was solved (69 s in the one unsolved trial that reached it); in
off 3 it happened to be the last trial to end. That tail is the task's own verifier time, not a stall.
