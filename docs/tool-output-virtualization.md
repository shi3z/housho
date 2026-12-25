# Tool output virtualization: what exists, baseline, replay, design, protocol

Status: analysis and proposal (2026-12-24). Nothing is implemented; no model was run. Numbers come from
`scripts/tool_output_replay.py` over the four finished jobs of `results/official_benchmarks/dev_load_switches/`
(load_default_p8, load_switches_p8, load_default_p16, load_switches_p16: 48 sessions, mode D, think budget 512, 20,000
generated tokens; `load_default_p32` was still running and is not included). Full tables in `_analysis/` there:
`tool_output_replay.md`, `.json`, one row per call in `tool_output_calls.csv`. Status of each number: **MEASURED**
(ledger, counters), **RECONSTRUCTED** (stored text, the runtime's truncation and tokenizer re-applied, checked against
a measurement), **ARITHMETIC** (replay; no trajectory was re-run).

## 1. What the runtime does today

| piece of the idea | today | where |
|---|---|---|
| complete output kept on the host | yes: every result is written to the session's memory archive before it is cut (`segments.log`, on disk, address `#N`) | `src/agent/agent.cpp:3493`, `include/housho/memory.h:3-9` |
| what the harness returns | exit code and the last 200,000 bytes of stdout+stderr | `benchmarks/harness/housho_harbor.py:139` |
| cut in the context | output over `tool_output_chars` = 6,000 bytes becomes the first 4,000 + `[... N characters omitted ...]` + the last 2,000 bytes; with `memory_tools` a line `[full output archived at #N]` follows | `agent.cpp:111-114`, `3577-3580`; option at `include/housho/agent.h:194`, `src/server/serve.cpp:488` |
| exit code, sizes, errors, id | exit code: first line of a `run` result. Total bytes and lines: no (only the number of omitted characters). Error or warning lines: not extracted (the runtime keeps the last line of a test run and the first line of a failed call for its own record). Id: `#N`, shown only when the output was cut and `memory_tools` is on | `agent.cpp:3851-3856`, `113`, `3541-3575`, `3579` |
| read a range by id | **missing**. `mem_read(addr)` returns the whole segment, and that result goes through the same 6,000-byte cut: for a long output it shows the same head and tail again. The middle of an archived output cannot be reached | `agent.cpp:3907-3918`, `3577` |
| search a string by id | **missing**. `mem_search(query, kind, k)` is BM25 over all segments and returns one 240-byte snippet per segment; no search inside one segment, no line numbers | `agent.cpp:3869-3906`, `src/memory/memory.cpp:238-246` |
| file paging, `file_pages`, `file_prefetch` | `read_file(path, offset, limit)`, default 400 lines, with `[N more lines]`; `list_dir` up to 300 entries. Files read whole stay in view across a rebuild as far as the budget allows (`read_file` only, not `run cat`) | `agent.cpp:3766-3784`, `3836-3842`, `2577-2594`; `agent.h:69-73` |
| `working_memory` | changes, last 5 test runs (exit, command, last line, `#N`), last 6 failures, rendered into every rebuilt context | `agent.cpp:2483`, `2560-2575` |
| after a compaction | a result appears as `#N result: ` + cut to 1,500 bytes (1,000 head + 500 tail); memory views 700; segments pinned with `mem_pin` 1,500; the newest turns that fit into `keep_recent` x 3 = 9,000 bytes. Results pending when a rebuild happens are never evaluated in full: they appear as digest lines only | `agent.cpp:2390-2431`, `2640`, `2678-2688`, `3631-3635`, `3946-3953` |
| repeated-call refusal | same call with the same arguments while nothing changed: refused with a pointer to `#N`. Any `run` or write clears the table, so `run` itself is never refused | `agent.cpp:3430-3449`, `3500-3508` |
| stall detection | `stall_turns` (12 in mode D) turns without a file change or a new test outcome: rebuild with a notice | `agent.cpp:3611-3630` |
| token ledger | characters of pending results by kind (`pc_tool_`, `pc_mem_`) become shares of the turn's measured prompt (`pf_tool`, `pf_mem`); per turn: `prompt`, `prompt_cached` | `agent.cpp:3582`, `3225-3236`; `serve.cpp:402-406` |
| per-call record | `session.json` trace: command, duration, exit code, `output_bytes`, first 2,000 bytes. Tokens per call are not logged | `serve.cpp:392-393` |

So the store, the address and a head/tail cut exist. Missing: metadata (bytes, lines), error-line extraction, a
range read, a search inside one output, a token-based threshold, and a per-call token log.

## 2. Baseline: tokens of tool output per call

Method. `segments.log` holds the complete result of every call. The script re-applies the cut of `agent.cpp`,
tokenizes with the runtime's tokenizer (`build-native/native_tokenize`, CPU) and rebuilds the next turn's prompt.

Check against the ledger (MEASURED `prompt` per turn): of 1,503 turns whose prompt consists of the previous turn's
results, the rebuilt prompt equals the measured one on 1,055, and on the other 448 after subtracting the forced
closing of the think block (a constant 27 tokens, present exactly when the runtime closed the thinking): 100 %,
maximum error 0. Sum of results 991,754 tokens RECONSTRUCTED vs `pf_tool + pf_mem` = 991,250 MEASURED (the counters
attribute by character share). 197 turns were followed by a rebuild (counter `compactions`: 199). Per-call tokens are
therefore RECONSTRUCTED with an error of 0 tokens per turn; no bytes-per-token estimate is used (observed: 3.01).

Totals of the 48 sessions (MEASURED): 2,062,539 evaluated prompt tokens, 702,883 generated; `pf_tool` 919,837,
`pf_mem` 71,413, rebuilds 1,018,938 in 199 compactions (67 by stall); GPU busy 8,877 s. At 1.3 ms per token prompt
evaluation is about 2,680 s, 30 % of the GPU busy time.

Of 2,165 calls, 1,915 were evaluated as new prefill, 246 entered the context only as digest lines of a rebuild, 4
never. Tokens of the `<tool_response>` block per call, as evaluated (RECONSTRUCTED):

| set | calls | p50 | p90 | p99 | max | mean | sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| all results, as shown | 1,915 | 261 | 1,474 | 2,231 | 4,464 | 518 | 991,754 |
| the complete outputs (not shown in full) | 1,915 | 256 | 1,503 | 3,197 | 26,238 | 578 | 1,107,093 |

| shown tokens per call | calls | share of calls | share of result prefill |
|---|---:|---:|---:|
| 0-512 | 1,217 | 63.6 % | 18.8 % |
| 513-1,024 | 349 | 18.2 % | 26.2 % |
| 1,025-2,048 | 325 | 17.0 % | 48.5 % |
| > 2,048 | 24 | 1.3 % | 6.5 % |

| command type (fixed regex classes in the script) | calls | tokens | share | p50 | p90 |
|---|---:|---:|---:|---:|---:|
| file read (`read_file`, `cat`, `head`, `sed -n`, `git diff`, ...) | 467 | 444,075 | 44.8 % | 1,001 | 1,746 |
| ls / grep / find | 393 | 196,488 | 19.8 % | 251 | 1,368 |
| other (scripts, one-off commands) | 576 | 180,732 | 18.2 % | 155 | 764 |
| memory tools | 119 | 69,364 | 7.0 % | 630 | 922 |
| build | 156 | 68,642 | 6.9 % | 216 | 1,281 |
| package install, test run, file write | 204 | 32,453 | 3.3 % | - | - |

Three facts bound the idea. (1) The 6,000-byte cut already is a cap of about 2,000 tokens: only 127 of 2,165 results
exceeded it, and the complete outputs are 12 % larger in total than what was shown; the model limits output itself
(`| tail -5`, `head -40`). (2) 75 % of result prefill comes from calls of 513-2,048 tokens. (3) 45 % of it is file
content; tests, builds and installs together are 10 %. Today the model almost never goes back to a cut output: 2
`mem_read` calls on the 127 cut results.

## 3. Replay (ARITHMETIC)

Policy: a result whose complete output has more tokens than the threshold is replaced by the stub of section 4
(median 390-530 tokens); smaller ones are shown as today; memory tools and file writes are never replaced. "Hidden
text used": a later command of the model contains an identifier, path or number that occurs only in the lines the
stub hides and nowhere else the model had seen. It is a lower bound of the need to read (the model can use text
without copying a string from it). The trajectory is assumed unchanged.

| scope | threshold | replaced calls | new prefill saved | of result prefill | of all evaluated prefill | hidden text used later | GPU busy time saved, no follow-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| all tools | 1,024 | 336 (17.5 %) | 384,427 | 38.8 % | 18.6 % | 48 (14 %) | 5.6 % |
| all tools | 2,048 | 69 (3.6 %) | 110,059 | 11.1 % | 5.3 % | 25 (36 %) | 1.6 % |
| all tools | 4,096 | 9 (0.5 %) | 18,208 | 1.8 % | 0.9 % | 2 | 0.3 % |
| without file reads | 1,024 | 120 (6.3 %) | 135,511 | 13.7 % | 6.6 % | 15 (13 %) | 2.0 % |
| without file reads | 2,048 | 28 (1.5 %) | 50,074 | 5.1 % | 2.4 % | 9 (32 %) | 0.7 % |
| without file reads | 4,096 | 6 (0.3 %) | 12,574 | 1.3 % | 0.6 % | 2 | 0.2 % |
| (supplement) all tools | 512 | 596 (31.1 %) | 470,729 | 47.5 % | 22.8 % | 64 (11 %) | 6.9 % |

Cost side, threshold 1,024, all tools. One follow-up read = 512 + 20 prompt tokens and 60 generated tokens; 8.8 ms
per generated token (GPU busy time minus prompt evaluation, per generated token) against 1.3 ms per prompt token:

| share of replaced outputs that need one read | reads | net new prefill saved | generated tokens added | GPU busy time saved |
|---|---:|---:|---:|---:|
| 0 % | 0 | 384,427 | 0 | 5.6 % |
| log estimate (14 %) | 48 | 358,891 | 2,880 | 5.0 % |
| 50 % | 168 | 295,051 | 10,080 | 3.3 % |
| 100 % | 336 | 205,675 | 20,160 | 1.0 % |
| 50 %, each read a whole turn of 158 generated tokens (median of today's memory-lookup turns) | 168 | 295,051 | 26,544 | 1.7 % |

A generated token costs about 7 prompt tokens of GPU time and counts against the task's 20,000-token budget: a read
is paid mostly in the extra turn, not in the 512 tokens. At threshold 512 the saving is gone at 100 % reads.

Repeated prefill. A rebuilt context shows a result as a digest line of at most 1,500 bytes, and the digest is filled
up to 9,000 bytes with the newest turns: a shorter line makes room for an older turn. The size of a rebuild is set by
the budget, not by the size of tool output. Results over 1,024 tokens that entered only through a digest: 62, 30,583
tokens today, 25,028 with the stub. The indirect effect is larger: less new prefill per turn means the budget is
reached later. Proportional rule (budget-triggered rebuilds 132 of 199, mean rebuild 5,120 tokens): about 150,000
repeated tokens fewer at 1,024 (all tools), 53,000 without file reads, 43,000 at 2,048. Stall rebuilds do not change,
and every follow-up turn is a turn without progress for the stall counter.

Control without new code: `tool_output_chars` 3,000 saves 204,434 tokens (9.9 % of evaluated prefill), 1,500 saves
438,996 (21.3 %), with no way for the model to reach what was cut.

Reading. 4,096 does nothing; 2,048 touches 1.4 results per session, a third of them with hidden text that was used.
Only 1,024 moves a relevant amount, and two thirds of it is file content, where a head and a tail are the wrong view.
The realistic ceiling is 5 % of GPU busy time, 2 % without file reads.

## 4. Minimal design for a first test (not implemented)

Options (default off; passed through the harness's existing `options` argument, `housho_harbor.py:119-120`):
- `tool_output_virtual` (bool, false); `tool_output_virtual_tokens` (int, 1024): threshold on the token count of
  the complete output (`eng.tokenize`, CPU)
- `tool_output_virtual_files` (bool, false): when false, `read_file` and `run` commands that start with
  `cat|head|tail|sed -n|nl|less` are shown as today

Stub (exactly what the replay used; `make_stub()` in the script):
```
exit status 1
[output kept outside the context: 48213 bytes, 912 lines, ref #231. Below: lines 1-10, 3 of 7 other lines that look
like errors or warnings, lines 898-912. out_read(ref, line, count) shows a range, out_search(ref, text) finds lines.]
<first 10 lines, at most 600 bytes, each line cut at 160 bytes>
[errors/warnings, line: text]
412: src/gc.c:88: error: 'pool' undeclared        <at most 8 such lines, 600 bytes>
[...]
<last 15 lines, at most 900 bytes>
```

Error pattern (fixed, case-insensitive; `ERR_RE` in the script): `error|fatal|fail(ed|ure|s)|exception|traceback|
panic|segmentation fault|core dumped|undefined reference|no such file|not found|permission denied|cannot|unable to|
denied|warning|assert|killed|timed out`, `^E\s`, `^make.*\*\*\*`, caret lines. A stub that is not smaller than
today's text is not used.

Tools (registered beside the memory tools, available when `tool_output_virtual` is on):
- `out_read(ref: integer, line: integer = 1, count: integer = 40, byte: integer?, bytes: integer?)`: lines
  `line .. line+count-1` of segment `ref`, or a byte range for outputs without line breaks. Returns
  `#ref lines a-b of N` and the text, cut at a line boundary at `tool_output_virtual_read_tokens` (512), with the
  next line number when more follows.
- `out_search(ref: integer, text: string, context: integer = 0, max: integer = 10)`: case-insensitive substring
  match per line; returns `line: text` for up to `max` hits (lines cut at 160 bytes) and the total number of hits.

Store: none new. The complete output is the archive segment written at `agent.cpp:3493`; `ref` is its address;
`MemoryStore::read` loads it from disk on demand (at most 200,000 bytes per result). `file_pages` is not involved.

Interactions:
- Hook: at `agent.cpp:3577`, after the runtime has taken what it needs from the complete output (test tail,
  failure line, `last_fail_`): these keep using the complete text.
- Compaction: `digest()` shows the stub's status and header line plus its tail for a virtualized segment, not
  1,500 bytes of the raw text (a map address -> stub in the agent). `pending.size()/3` in the trigger shrinks by itself.
- Stall detection: follow-up reads are not exempt. They are turns without progress; the count of stalls is a metric.
- Repeated-call refusal: `out_read`/`out_search` with identical arguments are refused like memory calls. `run` is
  never refused today, so re-running a command to see its output stays possible; the stub says the output is kept.
- Token ledger: the stub is counted under `pf_tool` (it goes through `pc_tool_`), follow-up results under a new class
  `pf_virtual` (new `pc_virt_`), their call tokens under `tok_mem`.

Log per call, new `<data>/ledger/<session>.calls.jsonl` through a callback like `on_turn`: turn, address, tool,
first 80 bytes of the command, exit status, complete bytes / lines / tokens, shown tokens, cut by the old rule,
virtualized, stub tokens; for `out_read`/`out_search`: ref, range or text, returned tokens, hits. Counters in the
result: `virt_outputs`, `virt_tokens_hidden`, `virt_reads`, `virt_read_tokens`, `virt_searches`,
`virt_search_tokens`, `virt_outputs_read` (distinct refs read at least once).

Size: about 250 lines (stub 45, two tools 60, hook and digest 25, counters and call log 45 in `agent.cpp`/`agent.h`;
options and result fields 25 in `serve.cpp`; a CPU test with the tiny model 50). The harness needs no change.

## 5. Experiment proposal (to be registered before any run)

Question: does a stub with range read and search in place of large tool output lower the evaluated prompt tokens per
generated token under agent load without lowering the number of solved tasks?

- Conditions, one binary, differing only in session options: **A** baseline (`tool_output_chars` 6,000);
  **B** `tool_output_virtual` at 1,024 tokens, file reads shown as today; **C** the same with
  `tool_output_virtual_files` on. 2,048 and 4,096 are not run: the replay gives them at most 1.6 % and 0.3 % of GPU time.
- Tasks and budgets as in the load runs: the eight pilot tasks, mode D, think budget 512, 20,000 generated tokens,
  8 concurrent sessions, official limits and verifier. Two runs per condition, order A B C then C B A. Each run
  starts below 70 °C; the share of time under a thermal limit is reported and a pair with different shares is not
  compared on speed. About 6 runs of 40-45 minutes.
- Metrics per run: new prefill tokens (`pf_tool`, `pf_mem`, `pf_virtual`), repeated prefill tokens
  (`compact_evaluated`) and rebuilds (by budget, by stall), evaluated prompt tokens per generated token, virtualized
  outputs, follow-up reads and searches with their prompt and generated tokens and the share of virtualized outputs
  read at least once, solved, solved per GPU-busy-hour, wall time, GPU busy time.
- Primary metric: evaluated prompt tokens per generated token, all classes, follow-ups included (baseline of the four
  load runs: 2.70-3.27; the two 16-session runs differed by 19 %, the two 8-session runs by 2.5 %). Expected from
  the replay before follow-ups, rebuild effect included: B about -9 %, C about -26 %.

Decision rule, fixed now:
- **Adopt as candidate** (goes to the development set, still default off) if all hold over both runs: the primary
  metric is lower than A by more than 10 % and by more than the difference between the two runs of either arm;
  solved (of 16) is not lower than A by more than 1; solved per GPU-busy-hour is not lower than A in both pairs;
  generated tokens in follow-up turns are at most 5 % of all generated tokens.
- **Drop** if any holds: solved is lower than A by 3 or more of 16; the primary metric is lower by less than 5 %;
  more than one follow-up read per virtualized output on average; follow-up turns take more than 10 % of the
  generated tokens; stall rebuilds per session rise by more than 50 %.
- Otherwise **not resolved**: one more pair of runs for the better of B and C, then adopt or drop by the same rules;
  no third round. Solved counts of 16 trials do not rank B against C; only the drop criterion uses them.

## 6. Limits
- The replay keeps the logged trajectories. A model that sees a stub acts differently; solved tasks are not predicted.
- "Hidden text used" counts copied strings only. For file content the true need to read is higher, possibly every
  time: the 0-100 % bracket is the honest range, 14 % its lower end.
- Stub sizes were set once and not tuned. GPU time uses 1.3 ms per prompt token (given) and a derived 8.8 ms per
  generated token; the fewer-rebuild effect is a proportional rule, not a simulation of the budget.
- Four jobs pooled (the kernel switches of two of them do not change logits), 48 sessions of 8 tasks: the task mix
  decides the shares by command type.
- The command classes are regular expressions over the command line; a script that prints a file counts as "other".
