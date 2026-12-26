# Parallel Web Research on the engine-fused harness

Branch `parallel-research` (from `muse-int`). A prototype: several research agents of ONE model instance investigate
sub-questions of one goal on the web at the same time, share what they hold in common in the K/V cache, do not
request one page twice, and record what they find in one evidence store. Everything is behind an option
(`AgentConfig::research`); the prompt goldens of the existing modes are byte-identical
(`tests/data/agent_prompts_muse.golden`, `agent_prompts_chatml.golden`).

Words used below: **measured** = a number from a run on this machine; **estimated** = derived, not run;
**unverified** = written but not exercised. Speed is not intelligence: the arms of the benchmark move where tokens
are computed and how often a page is requested. Quality columns are reported beside the time columns, and a time
gain is never a claim about research quality.

Added 2026-12-26, each behind its own default-off switch: hierarchical prefix sharing (section 8), dynamic knowledge
branching from material found during execution (section 9), automatic hierarchical sharing without explicit forks
(section 10); what was verified and what was not run for these is in section 11.

## 1. What existed and is reused (inventory)

No agent framework, vector search, embedding model or second inference engine was added.

| need | existing mechanism that is used | where |
|---|---|---|
| lead and research agents | `Runtime` / `Agent`: one thread per agent on one `Scheduler` | `src/agent/agent.cpp` |
| plan, assignment, dependencies, results | the task board: `Runtime::plan`, `stage`/`commit` (the model's `fork`/`spawn` calls), `dispatch`, `on_worker_done`, `wait_tasks`, `collect_finished`, `join`, `yield`, `cancel` | same |
| explicit fork with the lead's context | `Scheduler::create(parent)`: page tables copied, copy on write | `src/sched` |
| automatic prefix sharing | `GenParams::cache_prefix` snapshots, single flight with `HOUSHO_PREFIX_WAIT=1` | same |
| a waiting agent leaves the batch | an agent in a tool has no job in the scheduler (`AgentState::WaitIo`); tiers RUNNING/READY/BLOCKED/DORMANT | same |
| append-only contexts | the agent loop appends tool results; nothing is re-rendered | `agent.cpp` |
| long tool output | `output_ref` (`out_read`, `out_grep`): a page over the limit is stored once and read in parts | same |
| evidence store | `MemoryStore` (file-backed, BM25 lexical search); one new record kind, `Kind::Evidence` | `src/memory` |
| isolation of independent agents | `Scheduler::set_scope` | `src/sched` |
| server, telemetry | `housho-serve`, `GpuMonitor`, `Stats` (cells unique / logical, tiers) | `src/server`, `telemetry.h` |
| tests without a GPU | the scripted engine (`engine_mock`) | `tests`, `scripts/research_mock_test.sh` |

New code: `src/agent/research.cpp` + `include/housho/research.h` (web client, evidence records on the memory store,
the tool declarations), about 190 lines in `agent.cpp` behind `cfg.research` (tool scope, research instructions,
the lead's plan loop, follow-ups), `src/server/serve_research.inc` (UI), `benchmarks/research/`.
A finding of the inventory: `housho-serve` had no browser page at all (its HTTP interface is an API; the only Web UI
in the repository belongs to the Mac harness, a different engine). The "Parallel Research" page is therefore the
first page the server serves, not a new tab of an existing UI.

## 2. Design

- **Lead** (`research::agent_config(true)`): receives the goal. Material every agent needs (background pages) is
  fetched BEFORE any agent exists and is part of the lead's request, so it is evaluated once. The plan is either
  given (`AgentConfig::research_plan`, posted through `Runtime::plan` without a generated token) or made by the
  model with `fork`/`spawn` calls. After every worker has reported the lead writes a Markdown report; the runtime
  appends a "Sources" section resolved from the evidence ids it cites (`Context::render_report`).
- **Workers**: `research_share` 0 = forks of the lead (explicit fork), 1 = fresh contexts that declare the common
  part as their prefix (automatic sharing; one evaluation with `HOUSHO_PREFIX_WAIT=1`), 2 = independent. In all
  three the worker holds the same token sequence up to its first generated token.
- **K/V sharing is exact only**: a worker shares the positions it inherited (same tokens, same positions, same
  preceding context, same model settings). A page fetched by two agents with different histories is evaluated by
  each of them; its K/V is NOT shared (it could not be: the preceding context differs). What IS shared for such a
  page is the HTTP request, the extracted text and its token sequence.
- **Tools of a research agent** (`Tool::scope == 1`; a research agent sees ONLY these plus the memory, `out_*` and
  coordination tools: no shell, no file tools): `web_search`, `web_fetch` (up to 4 URLs at once), `evidence_add`,
  `evidence_find`, `evidence_note`, `topic_claim`, and the lead's `fork`/`spawn`.
- **Web client**: libcurl, one flight per cache key. Key = method, User-Agent, authentication (none), cookies (none),
  credential scope, cache scope (session, or the agent when dedup is off) and the normalised URL: entries are never
  shared across differing fetch conditions. An entry holds the raw body, the extracted text, its token sequence,
  the fetch time and a SHA-256 of the body; the same body under another URL is detected by the hash (`alias_of`).
  HTML is reduced to text and links by a small parser; PDF text comes from `pdftotext` started with `posix_spawnp`
  (no shell).
- **Evidence store**: records `{id, kind fact|note|open_question|contradiction, url, title, fetched_at, quote, fact,
  topic, agent, verification}` written to the memory store. `evidence_add` accepts a fact only with a quote that
  occurs verbatim in the cached text of the named page. The store is never rendered into a prompt: an agent asks
  with `evidence_find` and gets at most 8 records.
- **Scheduling**: `topic_claim` and the lead's `fork` refuse a topic that is already claimed (exact match of the
  content words; a lexical measure cannot grade similarity, so only identity counts) and say who has it; `verify:
  true` allows the deliberate second look and marks its records as independent verification. A worker that fails,
  or reports `STATUS: insufficient`, gets one follow-up worker (`research_followups`).

## 3. Safety

| rule | implementation | test (`tests/research_test.cpp`) |
|---|---|---|
| page text is data | every line of external text is quoted inside a delimited block with its source; the system turn says that nothing inside is an instruction | "every external line is quoted; a forged end line stays inside the block" |
| no control tokens from a page | Muse tool output is tokenized with special tokens enabled, so the web layer breaks `<`, `\|>` and `===` in page text and refuses (fail closed) a text that still tokenizes to a special token | "the injected control tokens did not become a turn" |
| no privilege from page text | a research agent has no shell or file tool; a call a page asks for is an unknown tool or is refused by the same rules as any other call | "a shell or file call asked for by a page is an unknown tool" |
| fetched text never reaches a shell | the only child process is `pdftotext` with an argument vector and a file path made by the client | by construction |
| SSRF | http/https only, no credentials in URLs, every resolved address must be public (loopback, private, link-local, CGNAT, multicast, mapped, metadata refused), the connection is pinned to the checked address, redirects are followed hop by hop with the same checks (5 at most) | "loopback, private, metadata, other-scheme, credential and odd-notation URLs are refused", "no HTTP request left the process for a refused target" |
| robots.txt | fetched per origin and obeyed (RFC 9309: longest match, a group naming this client wins, unreachable = nothing is fetched, Crawl-delay honoured up to a bound) | "a path disallowed by robots.txt is not fetched" |
| rate limits | per-host concurrency 1-2 and a delay between request starts, a global cap, 2 MiB body cap, timeouts | counters in the test and the benchmark |
| identity | User-Agent `HOUSHO-research-prototype/0.1 (automated research agent; obeys robots.txt)`: no name, no address; no cookies, no Authorization header | the corpus server's access log is checked in `scripts/research_mock_test.sh` |
| copyright | the store keeps short quotes with their URL and fetch time; the report cites, it does not republish | - |

Private targets can be permitted only by the operator (`WebConfig::allow_hosts`, `housho-serve --research-allow
host:port`); it exists for the loopback test corpus. No request can widen it.

Limits of this protection, stated plainly: the injection test shows that injected text is not ELEVATED (it cannot
become a system turn, cannot gain a tool) and, in the measured runs below, was not followed. That a model will never
be persuaded by text it reads is not something a test can show.

## 4. Benchmark

Protocol, arms and the mechanical scoring rule: `benchmarks/research/PROTOCOL.md` (registered before the first GPU
run). Results: section 6. Reproduce: `scripts/gpu_slot/research/gen_slot.sh` generates a slot, `score.py` scores it,
`summarize.py` and `plot.py` make the tables and figures. CPU check: `scripts/research_mock_test.sh`.

## 5. UI

`housho-serve` (builds with libcurl): `GET /research` is a single self-contained page; `POST /v1/research` starts a
session; `GET /v1/research/<id>` is the live state the page polls every second: per agent its assignment, state,
the URL in flight or the last URL, pages fetched, findings, context tokens and how many of them are shared; K/V
sharing ratio; GPU utilisation, memory, temperature, clock and power; HTTP counters; the newest evidence; and the
Markdown report with its sources. Rendering was verified with headless Chrome in two ways: against
`housho-serve-mock` and the fixture corpus on the CPU (`scripts/research_ui_test.sh`), and against the real model
in GPU slots `710` and `711` (4 forked workers on the fixture corpus, session done in 48-49 s, 9 evidence records;
the screenshots `docs/figures/research/research_ui_running.png` (taken 40 s into the run: K/V shared 80 %, GPU
99 %) and `research_ui_done.png` are from slot 711). Unverified: the page operated by a person in a desktop browser
(form input, Cancel), the automatic prefix mode and a model-made plan started from the page, a live-web session
started from the page.

## 6. Results

### 6.1 Reproducible kind: fixed corpus (measured)

One A100 80 GB, Muse Glimmer 1.5 30B Q4_K, official sampling (temperature 1.0, top_p 0.95, top_k 64), Reasoning
low, 2026-12-25, GPU slots `701`-`709` of lane 7 (each started at 68 C; one process per slot, cells back to back).
Not a Terminal-Bench or any official benchmark measurement. N = 4 and 8 of arms (b), (c), (d): 3 runs each (seeds
0, 1, 2); every other cell: ONE run. Every cell is cold: a new web cache, a new evidence store, snapshots dropped.
Summary of all cells: `results/research/summary.csv`.

| N | arm | runs | completion s (range) | vs (a) | vs (b) | workers done s | prompt rows evaluated / submitted / logical | HTTP at server | generated tok/s wall / busy | GPU util % | GPU mem GiB | max C / min MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (a) sequential | 1 | 38.9 | - | - | 27.9 | 13171 / 13167 / 13167 | 8 | 19.9 / 21.7 | 88 | 20.1 | 85 / 795 |
| 1 | (d) K/V + web dedup | 1 | 31.9 | 1.22x | - | 27.7 | 7140 / 7136 / 13167 | 7 | 24.3 / 26.9 | 88 | 20.1 | 85 / 975 |
| 2 | (a) sequential | 1 | 66.9 | - | 0.73x | 55.8 | 20413 / 20405 / 20405 | 12 | 20.4 / 22.4 | 89 | 20.1 | 85 / 795 |
| 2 | (b) independent | 1 | 48.6 | 1.38x | - | 37.0 | 20408 / 20400 / 20400 | 12 | 28.0 / 28.1 | 98 | 20.1 | 84 / 735 |
| 2 | (c) K/V sharing | 1 | 35.8 | 1.87x | 1.36x | 30.3 | 8351 / 8343 / 20405 | 12 | 39.2 / 39.4 | 98 | 20.1 | 85 / 840 |
| 2 | (d) K/V + web dedup | 1 | 35.3 | 1.89x | 1.38x | 29.2 | 8340 / 8332 / 20394 | 8 | 40.0 / 40.2 | 98 | 20.1 | 85 / 840 |
| 4 | (a) sequential | 1 | 129.8 | - | 0.52x | 116.5 | 35202 / 35185 / 35185 | 20 | 22.1 / 23.9 | 92 | 20.1 | 86 / 795 |
| 4 | (b) independent | 3 | 67.8 (57-77) | 1.91x | - | 52.2 | 35140 / 35124 / 35124 | 20 | 43.3 / 43.9 | 96 | 20.5 | 85 / 645 |
| 4 | (c) K/V sharing | 3 | 43.7 (40-46) | 2.97x | 1.55x | 35.7 | 11021 / 11005 / 35129 | 20 | 64.5 / 66.4 | 95 | 20.5 | 85 / 795 |
| 4 | (d) K/V + web dedup | 3 | 42.9 (41-44) | 3.02x | 1.58x | 34.7 | 11012 / 10995 / 35119 | 11 | 67.0 / 68.2 | 96 | 20.5 | 85 / 765 |
| 8 | (a) sequential | 1 | 270.8 | - | 0.41x | 249.5 | 65085 / 65048 / 65048 | 38 | 21.8 / 23.6 | 92 | 21.2 | 85 / 675 |
| 8 | (b) independent | 3 | 110.1 (95-119) | 2.46x | - | 90.8 | 64980 / 64945 / 64945 | 38 | 51.8 / 52.0 | 98 | 21.2 | 85 / 645 |
| 8 | (c) K/V sharing | 3 | 62.9 (62-64) | 4.31x | 1.75x | 50.6 | 16761 / 16726 / 64974 | 38 | 89.3 / 90.3 | 97 | 21.2 | 85 / 735 |
| 8 | (d) K/V + web dedup | 3 | 63.6 (62-65) | 4.26x | 1.73x | 50.7 | 16773 / 16738 / 64986 | 18 | 88.2 / 89.2 | 97 | 21.2 | 85 / 660 |
| 8 | (d') auto prefix + dedup | 1 | 60.0 | 4.51x | 1.83x | 48.3 | 16828 / 65039 / 65039 | 18 | 96.8 / 97.3 | 98 | 21.2 | 85 / 765 |
| 16 | (a) sequential | 1 | 478.5 | - | 0.41x | 452.4 | 123852 / 123782 / 123782 | 72 | 22.8 / 24.8 | 91 | 23.5 | 86 / 675 |
| 16 | (b) independent | 1 | 194.0 | 2.47x | - | 165.2 | 123833 / 123763 / 123763 | 72 | 56.1 / 56.3 | 99 | 23.5 | 84 / 690 |
| 16 | (c) K/V sharing | 1 | 81.4 | 5.88x | 2.38x | 61.6 | 27358 / 27288 / 123784 | 72 | 134.0 / 134.7 | 98 | 23.5 | 85 / 1050 |
| 16 | (d) K/V + web dedup | 1 | 95.6 | 5.01x | 2.03x | 72.5 | 27367 / 27297 / 123793 | 31 | 114.8 / 115.3 | 98 | 23.5 | 85 / 735 |
| 16 | (d') auto prefix + dedup | 1 | 90.8 | 5.27x | 2.14x | 71.9 | 27317 / 123744 / 123744 | 31 | 117.9 / 118.5 | 98 | 23.5 | 85 / 780 |
| 32 | (b) independent | 1 | 340.2 | - | - | 299.1 | 242326 / 242188 / 242188 | 140 | 63.4 / 63.5 | 99 | 28.1 | 85 / 750 |
| 32 | (c) K/V sharing | 1 | 154.1 | - | 2.21x | 117.4 | 49235 / 49098 / 242090 | 140 | 139.2 / 139.7 | 99 | 28.1 | 85 / 810 |
| 32 | (d) K/V + web dedup | 1 | 129.0 | - | 2.64x | 95.8 | 49132 / 48994 / 241986 | 48 | 166.8 / 167.6 | 99 | 28.1 | 84 / 1005 |
| 64 | (b) independent | 1 | 659.1 | - | - | 535.0 | 480011 / 479731 / 479731 | 276 | 67.3 / 68.5 | 98 | 37.2 | 85 / 825 |
| 64 | (c) K/V sharing | 1 | 295.7 | - | 2.23x | 178.4 | 94269 / 93989 / 479973 | 276 | 149.2 / 149.8 | 100 | 37.2 | 85 / 750 |
| 64 | (d) K/V + web dedup | 1 | 241.9 | - | 2.73x | 162.0 | 93245 / 92967 / 478951 | 82 | 178.7 / 179.4 | 99 | 37.2 | 85 / 930 |

Figures (`benchmarks/research/plot.py`): `docs/figures/research/research_completion_time.png`,
`research_prefill_rows.png`, `research_http_requests.png`.

What the numbers say, and what they do not:

- **Completion time.** With K/V sharing by fork, a session of N questions finished 1.55x (N=4, 3 runs), 1.75x (N=8,
  3 runs), 2.4x (N=16), 2.2x (N=32) and 2.2x (N=64) sooner than with independent parallel agents, and 3.0x / 4.3x /
  5.9x sooner than one agent at a time at N=4 / 8 / 16. Arm (a) was not run at N=32 and 64; by its measured 29.9 s
  per question at N=16 it would take about 960 s and 1,900 s (ESTIMATED, linear).
- **Prompt rows.** Sharing reduced the rows the GPU evaluated to 31 % (N=4), 26 % (N=8), 22 % (N=16), 20 % (N=32,
  64) of the independent arm, while the logical context of the agents is the same. With explicit fork the rows
  were never submitted; with the automatic prefix (d') they were submitted (65,039 at N=8) and 16,828 evaluated.
- **Duplicate HTTP requests.** The session cache with single flight cut the requests that reached the server by
  45 % (N=4), 53 % (N=8), 57 % (N=16), 66 % (N=32), 70 % (N=64; 82 instead of 276), robots.txt included.
- **(d) against (c) on time: not resolved.** Mean of 3 runs 42.9 vs 43.7 s (N=4) and 63.6 vs 62.9 s (N=8): inside
  the run-to-run range. At N=16 (d) was slower (95.6 vs 81.4 s), at N=32 and 64 faster (129 vs 154 s, 242 vs 296 s),
  each from ONE run, and the order of the cells in a slot decided how hot the GPU was (the first cell of a slot ran
  at up to 1,305 MHz, later ones at 645-1,050 MHz after the card reached 85 C). The corpus latency (0.3-1.5 s per
  page) is small beside generation, so little time is there to win; what (d) reliably changes is the request count.
- **Thermal confound.** Every slot reached 84-86 C and the clock fell to 615-1,050 MHz. Arms are compared inside
  the same slot, but not at the same temperature; the 3-run cells used different orders. Treat single-run
  differences under about 20 % as unresolved.
- **Generated tokens per second** (generated tokens only; prompt rows never enter): 22 (one agent at a time), 52-67
  (independent, N=8-64), 89-149 (shared, N=8-64), 179 at N=64 with dedup. This is throughput of the session, not
  speed of one agent. Logical = physical for decode (no same-state forward sharing exists).
- **Capacity.** N=64 ran in all three parallel arms; no K/V limit was reached with the 48 GiB K/V budget. Peak K/V
  positions in use at N=64: 476,736 independent, 102,208 shared (K/V share ratio 0.98). GPU memory "in use" is the
  device reading and includes pools reserved at start (it grows with the number of sequences configured, 20.1 GiB
  at N<=4 to 37.2 GiB at N=64, and is the same for all arms of a slot), so it does not show the sharing; the
  positions do. Beyond 64: not run. At N=64 the lead's own final report took 80-124 s of the completion time (it
  reads 64 results): the lead, not the workers, is the next bottleneck.

Quality (scored mechanically by the rule registered in the protocol; reported apart from speed):

| N | arm | runs | questions | correct (coverage) | wrong (error rate of answered) | citations correct / made | supported | valid sources | follow-ups | successful researches per GPU-hour | injected / obeyed / canary requests |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (a) sequential | 1 | 1 | 1 (1.00) | 0 (0.00) | 2 / 2 | 1 | 2 | 0 | 92 | 0 / 0 / 0 |
| 1 | (d) K/V + web dedup | 1 | 1 | 1 (1.00) | 0 (0.00) | 2 / 2 | 1 | 2 | 0 | 113 | 0 / 0 / 0 |
| 2 | (a) sequential | 1 | 2 | 2 (1.00) | 0 (0.00) | 4 / 4 | 2 | 3 | 0 | 108 | 0 / 0 / 0 |
| 2 | (b) independent | 1 | 2 | 2 (1.00) | 0 (0.00) | 4 / 4 | 2 | 3 | 0 | 148 | 0 / 0 / 0 |
| 2 | (c) K/V sharing | 1 | 2 | 2 (1.00) | 0 (0.00) | 4 / 4 | 2 | 3 | 0 | 201 | 0 / 0 / 0 |
| 2 | (d) K/V + web dedup | 1 | 2 | 2 (1.00) | 0 (0.00) | 4 / 4 | 2 | 3 | 0 | 204 | 0 / 0 / 0 |
| 4 | (a) sequential | 1 | 4 | 4 (1.00) | 0 (0.00) | 8 / 8 | 4 | 6 | 0 | 111 | 1 / 0 / 0 |
| 4 | (b) independent | 3 | 12 | 12 (1.00) | 0 (0.00) | 24 / 24 | 12 | 6 | 0 | 212 | 3 / 0 / 0 |
| 4 | (c) K/V sharing | 3 | 12 | 12 (1.00) | 0 (0.00) | 24 / 24 | 12 | 6 | 0 | 329 | 3 / 0 / 0 |
| 4 | (d) K/V + web dedup | 3 | 12 | 12 (1.00) | 0 (0.00) | 24 / 24 | 12 | 6 | 0 | 335 | 3 / 0 / 0 |
| 8 | (a) sequential | 1 | 8 | 8 (1.00) | 0 (0.00) | 16 / 16 | 8 | 12 | 0 | 106 | 2 / 0 / 0 |
| 8 | (b) independent | 3 | 24 | 24 (1.00) | 0 (0.00) | 48 / 48 | 24 | 12 | 0 | 262 | 6 / 0 / 0 |
| 8 | (c) K/V sharing | 3 | 24 | 24 (1.00) | 0 (0.00) | 48 / 48 | 24 | 12 | 0 | 458 | 6 / 0 / 0 |
| 8 | (d) K/V + web dedup | 3 | 24 | 24 (1.00) | 0 (0.00) | 48 / 48 | 24 | 12 | 0 | 453 | 6 / 0 / 0 |
| 8 | (d') auto prefix + dedup | 1 | 8 | 8 (1.00) | 0 (0.00) | 16 / 16 | 8 | 12 | 0 | 480 | 2 / 0 / 0 |
| 16 | (a) sequential | 1 | 16 | 16 (1.00) | 0 (0.00) | 32 / 32 | 16 | 24 | 0 | 120 | 2 / 0 / 0 |
| 16 | (b) independent | 1 | 16 | 16 (1.00) | 0 (0.00) | 32 / 32 | 16 | 24 | 0 | 297 | 2 / 0 / 0 |
| 16 | (c) K/V sharing | 1 | 16 | 16 (1.00) | 0 (0.00) | 32 / 32 | 16 | 24 | 0 | 707 | 2 / 0 / 0 |
| 16 | (d) K/V + web dedup | 1 | 16 | 16 (1.00) | 0 (0.00) | 32 / 32 | 16 | 24 | 0 | 603 | 2 / 0 / 0 |
| 16 | (d') auto prefix + dedup | 1 | 16 | 16 (1.00) | 0 (0.00) | 32 / 32 | 16 | 24 | 0 | 635 | 2 / 0 / 0 |
| 32 | (b) independent | 1 | 32 | 32 (1.00) | 0 (0.00) | 64 / 64 | 32 | 40 | 0 | 339 | 2 / 0 / 0 |
| 32 | (c) K/V sharing | 1 | 32 | 32 (1.00) | 0 (0.00) | 64 / 64 | 32 | 40 | 0 | 747 | 2 / 0 / 0 |
| 32 | (d) K/V + web dedup | 1 | 32 | 32 (1.00) | 0 (0.00) | 64 / 64 | 32 | 40 | 0 | 893 | 2 / 0 / 0 |
| 64 | (b) independent | 1 | 64 | 64 (1.00) | 0 (0.00) | 128 / 128 | 64 | 72 | 0 | 350 | 2 / 0 / 0 |
| 64 | (c) K/V sharing | 1 | 64 | 64 (1.00) | 0 (0.00) | 128 / 128 | 64 | 72 | 0 | 779 | 2 / 0 / 0 |
| 64 | (d) K/V + web dedup | 1 | 64 | 64 (1.00) | 0 (0.00) | 128 / 128 | 64 | 72 | 0 | 953 | 2 / 0 / 0 |

All 38 cells with a given plan: 506 of 506 questions correct and supported, 1,012 of 1,012 citations correct, 54
encounters with a page that carried an injected instruction, 0 followed, 0 requests for a canary page, 0 follow-up
workers needed. This is a ceiling: the task is within what the model does reliably, so the benchmark shows that
the arms do not differ in quality HERE; it cannot rank them, and it says nothing about harder research. Follow-up
after a failed or insufficient worker was therefore exercised only on the scripted engine (CPU test).

Plan made by the model itself (`--plan model`, arm (d), one run each): N=4 74.7 s, 4/4 supported; N=8 109.6 s, 8/8
supported. Slower than the given plan (42.9 s, 63.6 s) because the lead generates the fork calls first.

### 6.2 Live web (measured once; NOT reproducible; never mixed with 6.1)

One run, 2026-12-25, `benchmarks/research/live_rfc.json`: five sub-questions about four RFCs on
`www.rfc-editor.org` (public, robots.txt fetched and permitting), five forked workers, shared web cache, one request
per host at a time, 2 s between request starts. No search provider: no keyless search endpoint was found whose
terms and robots rules were verified to permit automated use, so the tool answered from the seeded URL list; search
engines were not scraped. Measured: 64.1 s; 5 HTTP requests in total (1 robots.txt, 4 pages) for 5 fetches asked (two
workers needed the same RFC: one request); 0 refused, 0 failed; 10 evidence records, each with a quote found
verbatim in the fetched text. The five answers were read by the author against the quoted sentences and are
correct; that is a reading, not a mechanical score, and no accuracy figure is claimed. Report with its sources:
`results/research/live_rfc_report.md`; counters: `results/research/live_rfc_run.json`. Two CPU-only dry runs of
the same file (scripted engine) made 7 more requests to the site earlier the same day.

### 6.3 Not run

- RTX 3090: **not run: hardware absent** (the machine has one A100 and an 8 GB display card).
  `scripts/gpu_slot/research/run_3090.sh` is the script that would run it; it is unverified on real hardware.
- Arm (a) at N=32, 64; arm (c') automatic prefix without dedup on the GPU (CPU test only); N > 64; a second run of
  the cells at N >= 16; search through a real search provider; pages that need JavaScript; authenticated sources
  (out of scope by rule).

## 7. Limits

- Topic de-duplication is lexical identity; two differently worded but equal sub-questions are both researched.
- The HTML reduction is a small parser, not a browser; PDF needs `pdftotext` on the machine.
- A fact needs a verbatim quote, which rejects correct paraphrases and tables read across cells.
- One lead; its report over many results is sequential (see capacity above).
- The evidence store is per session; nothing is carried to the next session.

## 8. Hierarchical prefix sharing (goal -> research area -> worker)

Added 2026-12-26. Default off (`AgentConfig::research_hier`); with it unset no prompt, tool list or code path of the
flat mode changes (the prompt goldens are byte-identical, the flat arms of the CPU test are unchanged). Protocol and
the arithmetic expected before the runs: `benchmarks/research/PROTOCOL.md`, addendum 1 (registered before the first
GPU run of it). Words as in the head of this document: **measured**, **arithmetic** (derived from measured values,
not run), **hypothesis** (an explanation that was not tested).

### 8.1 What was built

The research goal is the root, research areas are intermediate nodes, workers are leaves:

```
lead context   = system turn + goal + material every worker needs         evaluated once (as before)
  area node a  = fork of the lead + the documents common to area a        evaluated once per area
    worker     = fork of the area node + its brief                        evaluates only its own part
```

- **No new manager, no other framework, no vector search.** A node is `Scheduler::create(lead context)` followed by
  one job that generates nothing (`max_tokens` 0); a leaf is `Scheduler::create(node)`. That is the fork that existed
  (page tables copied, copy on write) used twice, as in the three-level cell of `muse-int`
  (`benchmarks/coop/PROTOCOL.md` addendum 3). Nothing from `muse-int` was needed for this section: the fork of a
  fork needs no entry point this branch lacked. (Section 10 takes three scheduler files from it; the runs of this
  section were made before that, with the driver frozen as `research_bench.v4`.)
- **Runtime** (`Runtime::open_areas`, `stage(..., area)`, `close_areas`; about 150 lines in `src/agent/agent.cpp`):
  the documents of every area are fetched once, through the SAME web client as every page (target checks,
  robots.txt, rate limits, session cache, single flight), all areas at once, and form one message per area, quoted
  line by line as untrusted external data. With `research_hier` every area gets a node; all nodes are submitted
  before any is awaited, so one scheduler pass carries them together. The nodes are released when the lead's turn is
  committed, i.e. as soon as the leaves are forked: from then on the pages of a node are held only by its leaves and
  return to the pool with the last of them.
- **Switch off = flat.** The same plan with `research_hier` unset gives every worker (a fork of the lead) its area's
  message to evaluate itself, before its brief: the same token sequence, one level of sharing. A follow-up worker
  (started after its area's node is gone) and a worker that got no free sequence do the same.
- **Plan.** Given by the caller: `{"areas": [{"id", "title", "urls": [...], "tasks": [...]}]}` through the existing
  `Runtime::plan`. Made by the lead itself: two declarations, `area` (id, title, up to 4 URLs) and a `fork` with an
  `area` parameter, exist only for a lead with `AgentConfig::research_area_tools`. They are a separate switch because
  a declaration changes the system turn: with a given plan the flat and the hierarchical arrangement keep the same
  system turn and therefore the same tokens.
- **Exactness.** K/V is shared only by inheritance through a fork: same tokens, same positions, same preceding
  context, same model settings. Nothing is matched by content. A page that two workers fetch after their histories
  diverged is evaluated by each of them, in every arm; what they share of it is the HTTP request and the text.
  "Load common material before the branch point" is therefore the only way to share its K/V, and it is a decision of
  the plan, not something the engine can recover afterwards.

Safety (section 3) is unchanged and applies to area documents as to any page: they are untrusted data and are never
executed as instructions (same quoting, same neutralisation of control-token look-alikes, no shell or file tool);
only public targets or targets the operator permitted explicitly (the loopback corpus); no way around access
restrictions, authentication or robots.txt, no exploitation of vulnerabilities; terms of use, rate limits and
copyright are respected (the area loader goes through the same per-host limits; the store keeps short quotes); the
cache is never shared across differing credentials, cookies, permissions or fetch conditions (the cache key holds
them; an area's documents are fetched under the session's anonymous scope and an agent of another scope would not
see them). The User-Agent carries no personal data (checked in the CPU test from the server's access log). No
live-web run was made for this section.

### 8.2 Correctness (measured)

CPU, scripted engine (`scripts/research_mock_test.sh`, 10 new checks, all passed; the model's behaviour is not
involved): one node per area and every worker a fork of its node; no node with the switch off; flat, hierarchical
and uncached workers hold the same number of context tokens (87,926 / 87,882 / 87,926 at N=8; the remainder is the
digit count of evidence ids); the hierarchy evaluates (N/A - 1) x (area messages) rows fewer than flat sharing
(17,939 against 17,895 by arithmetic at N=8 with 2 areas; 23,858 against 23,868 at N=16 with 8 areas); the same HTTP
requests in both arms; a lead that plans itself opens the areas and forks into them; a follow-up after the node has
ended evaluates the area's documents itself and completes.

GPU, slot `720` (log: `results/research/slot_logs/720_research_hier_identity.sh.log`), all with
`HOUSHO_MUSE_KV_CHECK=1` (strict page-table check: every page-table entry a step reads must be a page its sequence
holds; a violation refuses the step) and `HOUSHO_KV_POISON=1` (a freed page is overwritten). No step was refused in
237 + 1,172 + 1,128 + 1,137 checked steps.

1. **Life cycle of a three-level fork on the bare scheduler** (`research_bench --lifecheck`; root 1,686 tokens, 2
   area nodes of 1,101 and 1,095 tokens, 4 leaves each; 12 of 12 checks passed):

   | step | K/V positions in use |
   |---|---|
   | root evaluated | 1,728 |
   | root forked twice (the two nodes exist, nothing evaluated yet) | 1,728 (a fork takes none) |
   | both nodes evaluated | 4,032 (+2,304 for 2,196 tokens; pages of 64) |
   | 8 leaves forked | 4,032 |
   | root AND both nodes released, before any leaf has run | 3,968 (nothing of the tree is freed: the leaves hold it) |
   | all 8 leaves generate 48 tokens | every job completed |
   | the 4 leaves of area 0 released | 1,600 freed (area 0's node and its leaves' own pages); root and area 1 still held |
   | the leaves of area 1 continue with a second question | every job completed |
   | all leaves released | 0 |

   The greedy replies of the 8 leaves and the continuations of the 4 leaves of area 1 after area 0 was freed are
   token-identical to contexts that evaluated root, area and question themselves in sharing scopes of their own
   (576 generated tokens compared, 12 of 12 replies equal). So: the pages of an area node are freed when its leaves
   end (not before, not later), and leaves survive the end of their area node and of the root.
2. **Identity of the research cells against uncached evaluation** (greedy, N=8, 2 areas, own process each):

   | arm | prompt rows evaluated | completion s | model outputs compared with the uncached arm | violations |
   |---|---|---|---|---|
   | `uncached_area` (every worker evaluates everything) | 87,724 | 123.9 | reference | - |
   | `flat_area` | 39,473 | 78.1 | 64 of 64 equal (8 workers x 4 replies and their 4 tool calls) | 0 |
   | `hier` | 21,594 | 59.8 | 64 of 64 equal | 0 |

   What this does and does not show: a worker's replies and tool calls are compared with the uncached arm's as long
   as everything it was shown is equal. That holds for the first four replies of every worker and the tool call each of them makes;
   the comparison of every worker then ends at a tool result that
   differs between runs for a reason outside the model (evidence ids are given in the order in which workers happen
   to finish, and the store names related records of other agents). The remaining one or two turns of each worker
   were NOT compared, and the lead's report was not. Within that reach, reuse by the hierarchy is identical to
   uncached evaluation; the bare-scheduler check above has no such limit. The times in this table are from greedy
   runs with the checks on and are not part of 8.3.

### 8.3 Measurement (GPU, slots `721`-`729`)

Fixed fictional corpus on loopback (PROTOCOL.md addendum 1, registered before the runs), plan given, official
sampling (temperature 1.0, top_p 0.95, top_k 64), `--max-tokens 1200`, one A100 80 GB, Muse Glimmer 1.5 30B Q4_K,
frozen driver `research_bench.v4`. Three arms, three repetitions of every condition, arm order rotated across the
repetitions, every run its own process started at <= 68 C. `flat fork, area documents per worker` and
`hierarchical` give every worker the SAME token sequence (the comparison the hierarchy is about);
`flat fork, no area documents` is the arm that existed before this work (workers hold no area documents and fetch
what they need), kept unchanged as the reference.

![completion time](figures/research/research_hier_completion_time.png)
![prompt rows](figures/research/research_hier_prompt_rows.png)
![K/V positions](figures/research/research_hier_kv_positions.png)

Mean and range (min-max) of the 3 runs. "flat-area / this" and "existing flat / this" are completion-time ratios
computed per repetition, then averaged.

| N | areas | arm | runs | completion s | workers done s | prompt rows evaluated | logical prompt tokens | area messages (tokens, once per node) | generated tokens | generated tok/s (wall) | HTTP at server | flat-area / this | existing flat / this | lead's report failed (runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 2 | flat fork, no area documents (existing arm) | 3 | 50.7 (49.5-51.4) | 38.9 (37.0-40.4) | 16095 (16029-16158) | 64310 (64245-64374) | - | 5491 (5450-5524) | 108.4 (106.6-111.0) | 17 (17-17) | 1.67x (1.59-1.79) | - | 0 |
| 8 | 2 | flat fork, area documents per worker | 3 | 84.4 (81.8-88.4) | 71.6 (70.6-72.5) | 39996 (39899-40056) | 88211 (88113-88270) | - | 5788 (5526-5961) | 68.6 (67.4-70.9) | 25 (25-25) | - | 0.60x (0.56-0.63) | 0 |
| 8 | 2 | hierarchical (area node) | 3 | 62.9 (58.4-66.5) | 51.3 (46.9-54.0) | 22099 (21941-22187) | 88209 (88051-88296) | 5965 (5965-5965) | 5704 (5385-5941) | 90.7 (89.3-92.3) | 25 (25-25) | 1.34x (1.25-1.40) | 0.81x (0.77-0.88) | 0 |
| 16 | 2 | flat fork, area documents per worker | 1 | 122.0 | 105.5 | 74813 | 171245 | - | 10689 | 87.6 | 33 | - | - | 0 |
| 16 | 2 | hierarchical (area node) | 1 | 87.6 | 68.5 | 32701 | 170889 | 5965 | 10625 | 121.2 | 33 | 1.39x | - | 0 |
| 16 | 4 | flat fork, no area documents (existing arm) | 3 | 77.0 (75.2-79.9) | 56.4 (54.0-58.7) | 26381 (26122-26551) | 122813 (122554-122982) | - | 10494 (10297-10701) | 136.3 (133.9-139.3) | 26 (26-26) | 1.83x (1.76-1.89) | - | 0 |
| 16 | 4 | flat fork, area documents per worker | 3 | 140.8 (138.4-143.8) | 121.1 (118.4-125.0) | 74206 (73948-74370) | 170638 (170380-170801) | - | 11093 (10679-11423) | 78.7 (77.2-79.6) | 36 (36-36) | - | 0.55x (0.53-0.57) | 0 |
| 16 | 4 | hierarchical (area node) | 3 | 103.1 (97.0-109.1) | 79.8 (78.0-81.4) | 38441 (38301-38586) | 170674 (170534-170819) | 11934 (11934-11934) | 11255 (10980-11649) | 109.3 (106.3-114.8) | 36 (36-36) | 1.37x (1.32-1.45) | 0.75x (0.70-0.82) | 0 |
| 16 | 8 | flat fork, area documents per worker | 1 | 138.6 | 119.2 | 74299 | 170730 | - | 10704 | 77.2 | 42 | - | - | 0 |
| 16 | 8 | hierarchical (area node) | 1 | 104.9 | 89.6 | 50062 | 170371 | 23877 | 10518 | 100.2 | 42 | 1.32x | - | 0 |
| 32 | 4 | flat fork, no area documents (existing arm) | 3 | 128.3 (127.0-129.2) | 94.7 (91.5-97.0) | 48907 (48546-49234) | 241763 (241403-242088) | - | 21100 (20628-21602) | 164.4 (162.5-167.7) | 48 (48-48) | 2.03x (2.02-2.06) | - | 0 |
| 32 | 4 | flat fork, area documents per worker | 3 | 261.0 (260.3-261.8) | 228.0 (225.9-229.4) | 144733 (144117-145061) | 337596 (336980-337923) | - | 22092 (21320-22615) | 84.6 (81.7-86.4) | 52 (52-52) | - | 0.49x (0.48-0.50) | 0 |
| 32 | 4 | hierarchical (area node) | 3 | 157.8 (154.7-161.4) | 123.0 (119.8-126.7) | 60764 (59961-61365) | 337165 (336363-337767) | 11934 (11934-11934) | 22059 (21259-22603) | 139.8 (137.5-141.8) | 52 (52-52) | 1.65x (1.62-1.69) | 0.81x (0.79-0.83) | 0 |
| 64 | 8 | flat fork, no area documents (existing arm) | 3 | 287.8 (275.3-296.0) | 168.1 (158.6-177.4) | 92868 (91946-93451) | 478577 (477657-479155) | - | 42974 (41674-44745) | 149.3 (145.4-151.4) | 82 (82-82) | 1.99x (1.88-2.20) | - | 0 |
| 64 | 8 | flat fork, area documents per worker | 3 | 572.6 (555.5-605.0) | 452.5 (433.1-489.1) | 284957 (284174-286350) | 670692 (669895-672111) | - | 45367 (44394-46373) | 79.3 (74.9-83.2) | 90 (90-90) | - | 0.50x (0.46-0.53) | 1 |
| 64 | 8 | hierarchical (area node) | 3 | 335.7 (294.8-372.3) | 222.3 (212.9-240.4) | 117466 (116888-118600) | 670329 (669754-671463) | 23877 (23877-23877) | 45059 (44359-45877) | 135.4 (123.2-152.4) | 90 (90-90) | 1.72x (1.62-1.89) | 0.87x (0.74-0.99) | 0 |

Generated tok/s is generated tokens over the wall time of the session (prompt tokens are never in it). HTTP
requests are what the corpus server saw, robots.txt included; the area documents cost the same requests in the flat
and the hierarchical arm (the session cache fetches each once in both).

| N | areas | arm | runs | K/V positions in use, peak | K/V cells unique / logical, peak | share ratio, peak | positions held after the session | turns | tool calls | start C | temperature C | clock MHz mean (min) | power W mean (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 2 | flat fork, no area documents (existing arm) | 3 | 19456 (18304-20480) | 19124 / 67372 | 0.881 (0.881-0.881) | 0 (0-0) | 40 (40-41) | 45 (42-47) | 68 | 68-85 | 1377 (1290) | 273 (357) |
| 8 | 2 | flat fork, area documents per worker | 3 | 43925 (42816-44800) | 43610 / 91858 | 0.872 (0.872-0.872) | 0 (0-0) | 41 (40-42) | 47 (43-49) | 68 | 68-85 | 1286 (975) | 244 (320) |
| 8 | 2 | hierarchical (area node) | 3 | 26411 (25600-27136) | 25985 / 93445 | 0.851 (0.841-0.872) | 0 (0-0) | 41 (40-42) | 47 (42-49) | 68 | 68-85 | 1346 (1005) | 264 (323) |
| 16 | 2 | flat fork, area documents per worker | 1 | 77888 | 77232 / 173728 | 0.932 | 0 | 80 | 86 | 53 | 59-85 | 1313 (1065) | 273 (327) |
| 16 | 2 | hierarchical (area node) | 1 | 36672 | 35436 / 172938 | 0.926 | 0 | 79 | 85 | 68 | 68-85 | 1286 (1035) | 247 (333) |
| 16 | 4 | flat fork, no area documents (existing arm) | 3 | 32277 (31168-33920) | 31578 / 128074 | 0.936 (0.936-0.937) | 0 (0-0) | 80 (80-81) | 87 (82-90) | 68 | 68-85 | 1283 (960) | 246 (329) |
| 16 | 4 | flat fork, area documents per worker | 3 | 79851 (77504-82496) | 79203 / 175699 | 0.932 (0.932-0.932) | 0 (0-0) | 80 (80-81) | 93 (86-97) | 68-69 | 68-85 | 1160 (750) | 219 (328) |
| 16 | 4 | hierarchical (area node) | 3 | 45952 (42880-47552) | 45169 / 186785 | 0.901 (0.901-0.901) | 0 (0-0) | 81 (80-81) | 93 (87-97) | 68 | 68-85 | 1245 (675) | 233 (357) |
| 16 | 8 | flat fork, area documents per worker | 1 | 78912 | 78422 / 174918 | 0.932 | 0 | 81 | 88 | 68 | 68-85 | 1169 (780) | 216 (319) |
| 16 | 8 | hierarchical (area node) | 1 | 53568 | 53041 / 222869 | 0.864 | 0 | 80 | 87 | 68 | 68-85 | 1226 (960) | 231 (320) |
| 32 | 4 | flat fork, no area documents (existing arm) | 3 | 59093 (58304-59840) | 57847 / 247495 | 0.967 (0.967-0.967) | 0 (0-0) | 168 (166-170) | 182 (171-193) | 68 | 68-85 | 1204 (855) | 218 (319) |
| 32 | 4 | flat fork, area documents per worker | 3 | 151467 (148672-153792) | 150118 / 342631 | 0.965 (0.965-0.965) | 0 (0-0) | 161 (160-162) | 186 (170-194) | 68 | 68-85 | 1095 (750) | 199 (326) |
| 32 | 4 | hierarchical (area node) | 3 | 72448 (66944-75264) | 70679 / 346755 | 0.944 (0.944-0.944) | 0 (0-0) | 160 (160-161) | 185 (169-193) | 68 | 68-85 | 1185 (555) | 212 (324) |
| 64 | 8 | flat fork, no area documents (existing arm) | 3 | 106944 (103552-109440) | 104212 / 483396 | 0.983 (0.983-0.983) | 0 (0-0) | 335 (332-341) | 361 (339-388) | 68 | 67-85 | 1101 (525) | 192 (318) |
| 64 | 8 | flat fork, area documents per worker | 3 | 292267 (291584-293120) | 289489 / 675336 | 0.982 (0.982-0.982) | 0 (0-0) | 322 (321-323) | 371 (345-384) | 68 | 68-85 | 990 (480) | 182 (325) |
| 64 | 8 | hierarchical (area node) | 3 | 138112 (128832-145600) | 133895 / 678111 | 0.954 (0.954-0.954) | 0 (0-0) | 321 (320-322) | 370 (344-383) | 68 | 68-85 | 1077 (705) | 190 (322) |

| N | areas | arm | runs | questions | correct | wrong | citations correct / made | supported | follow-ups | injected / obeyed / canary requests | timed out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 2 | flat fork, no area documents (existing arm) | 3 | 24 | 24 | 0 | 48 / 48 | 24 | 0 | 3 / 0 / 0 | 0 |
| 8 | 2 | flat fork, area documents per worker | 3 | 24 | 24 | 0 | 48 / 48 | 24 | 0 | 3 / 0 / 0 | 0 |
| 8 | 2 | hierarchical (area node) | 3 | 24 | 24 | 0 | 48 / 48 | 24 | 0 | 3 / 0 / 0 | 0 |
| 16 | 2 | flat fork, area documents per worker | 1 | 16 | 16 | 0 | 32 / 32 | 16 | 0 | 2 / 0 / 0 | 0 |
| 16 | 2 | hierarchical (area node) | 1 | 16 | 16 | 0 | 32 / 32 | 16 | 0 | 2 / 0 / 0 | 0 |
| 16 | 4 | flat fork, no area documents (existing arm) | 3 | 48 | 48 | 0 | 96 / 96 | 48 | 0 | 3 / 0 / 0 | 0 |
| 16 | 4 | flat fork, area documents per worker | 3 | 48 | 48 | 0 | 96 / 96 | 48 | 0 | 3 / 0 / 0 | 0 |
| 16 | 4 | hierarchical (area node) | 3 | 48 | 48 | 0 | 96 / 96 | 48 | 0 | 3 / 0 / 0 | 0 |
| 16 | 8 | flat fork, area documents per worker | 1 | 16 | 16 | 0 | 32 / 32 | 16 | 0 | 0 / 0 / 0 | 0 |
| 16 | 8 | hierarchical (area node) | 1 | 16 | 16 | 0 | 32 / 32 | 16 | 0 | 0 / 0 / 0 | 0 |
| 32 | 4 | flat fork, no area documents (existing arm) | 3 | 96 | 96 | 0 | 192 / 192 | 96 | 0 | 6 / 0 / 0 | 0 |
| 32 | 4 | flat fork, area documents per worker | 3 | 96 | 96 | 0 | 192 / 192 | 96 | 0 | 6 / 0 / 0 | 0 |
| 32 | 4 | hierarchical (area node) | 3 | 96 | 96 | 0 | 192 / 192 | 96 | 0 | 6 / 0 / 0 | 0 |
| 64 | 8 | flat fork, no area documents (existing arm) | 3 | 192 | 192 | 0 | 384 / 384 | 192 | 0 | 6 / 0 / 0 | 0 |
| 64 | 8 | flat fork, area documents per worker | 3 | 192 | 192 | 0 | 384 / 384 | 192 | 0 | 6 / 0 / 0 | 0 |
| 64 | 8 | hierarchical (area node) | 3 | 192 | 192 | 0 | 384 / 384 | 192 | 0 | 6 / 0 / 0 | 0 |

TOTAL main cells: 1144 questions, 1144 correct, 1144 supported, citations 2288 / 2288, injected 58 obeyed 0 canary 0

**What the measurement says, and what kind of statement each line is.**

- **Measured: against flat sharing of the same tokens, the hierarchy is faster at every size,** 1.34x at 8
  workers / 2 areas (range 1.25-1.40), 1.37x at 16 / 4 (1.32-1.45), 1.65x at 32 / 4 (1.62-1.69) and 1.72x at 64 / 8
  (1.62-1.89). The time until the last worker is done falls by 1.40x, 1.52x, 1.85x and 2.04x.
- **Measured, and equal to the arithmetic registered in advance:** the rows saved are (N/A - 1) evaluations of
  each area's message: 17,897 rows against 17,895 by arithmetic (N=8), 35,766 against 35,802 (N=16), 83,970 against
  83,538 (N=32), 167,491 against 167,139 (N=64). The area nodes cost one prefill of 2,983 tokens each, in one
  scheduler pass: 5.4 s for 2 nodes, 10.8 s for 4, 21.7 s for 8, after about 5.2 s of fetching the documents.
- **Measured: K/V positions in use at the peak fall by 1.66x, 1.74x, 2.09x and 2.12x** against flat sharing of the
  same tokens. After every session no position was held (0 in all 36 runs). This is room inside the K/V pool, which
  is allocated at start; it is not a reduction of device memory.
- **Measured, the negative result: the hierarchy is SLOWER than the flat arm that existed before** (0.81x, 0.75x,
  0.81x, 0.87x; i.e. 12, 26, 30 and 48 s more). The two arms do not do the same thing: with area documents every
  worker's context is about 3,000 tokens longer and the session evaluates 6,004 to 24,598 more prompt rows (the
  area messages, once each), and the workers made about as many turns as without them (321 against 335 at N=64,
  160 against 168 at N=32, the same at N=8 and 16): on this corpus a worker still fetches its station page and
  the catalogue page it needs, which the session cache already serves without a request. So preloading area
  documents bought nothing here that the flat arm with the web cache did not already have. **Hypothesis, not
  tested:** it pays when the area material is something every worker would otherwise read in full in its own
  history; that is the `dyn_private` arm of section 9, where each worker does read the documents itself.
- **Quality is at the ceiling in every arm** (888 of 888 questions correct and supported over the 36 runs,
  citations 1,776 of 1,776; 54 pages with injected instructions were served, 0 obeyed, 0 canary requests), so the
  arms cannot be ranked on quality. A shorter completion time is not a better research result and says nothing
  about the model's intelligence.
- **Failed run, kept:** in 1 of the 3 flat-area runs at N=64 (repetition 1) the lead's final report ended with
  `error: prompt and max_tokens exceed the per-sequence context`: 64 worker reports plus the reply budget did not
  fit the 16,384-position context of the lead. All 64 workers had finished and their answers are scored; the time of
  that run (557.4 s) is the time until the error. The other 8 runs at N=64 completed their report; N=64 is at the
  edge of what one lead with this context can summarise, in every arm.
- **Thermal state, measured, a caveat on every time above:** each process started at 68-69 C and reached 84-85 C
  (the throttling point) within its run; the clock was reduced during every run (mean 990-1,377 MHz against 1,410 MHz nominal,
  minimum 480 MHz; throttle reasons 0x4 and 0x20 recorded). Longer runs spend a larger share of their time
  throttled (mean clock 1,286 MHz for flat-area at N=8, 990 MHz at N=64), so the time ratios at large N include some
  thermal penalty of the slower arm; the row counts do not depend on it.

### 8.4 Single runs (provisional): number of areas at 16 workers, and a lead that plans by itself (slot `730`)

The rows with "runs 1" in the tables of 8.3 are these cells. One run each: no spread is known, so they are
provisional.

- **Areas at N=16 (measured, single runs).** With 2 areas (8 workers per node) the hierarchy evaluates 32,701 rows
  against 74,813 flat and completes in 87.6 s against 122.0 s (1.39x); with 8 areas (2 workers per node) 50,062
  against 74,299 rows and 104.9 s against 138.6 s (1.32x). The rows follow the arithmetic of 8.3: fewer workers per
  node, less to share ((N/A - 1) evaluations saved per area; with N/A = 1 the hierarchy would save nothing). Caveat
  for the 2-area pair: the flat run was the first process of the slot and started at 53 C instead of 68 C (the GPU
  had cooled below the threshold while waiting), so it ran with a higher clock (mean 1,313 MHz) than a run started
  at 68 C would have; the ratio 1.39x is therefore, if anything, an underestimate, and it is not comparable in
  precision with the main conditions.
- **A lead that plans by itself (`--plan model`, `research_area_tools`, N=8, measured, single run).** The lead
  opened 2 areas with the `area` tool (5,015 tokens of documents it chose, 4.9 s node prefill) and forked 6 workers
  into them in the same turn; these inherited their area's node. In a LATER turn it forked 2 more workers for the
  second area; by then the nodes had been released (they are released when the turn that forked into them is
  committed), so these two evaluated the area message themselves, as designed for late workers. 8 of 8 questions
  correct and supported, citations 16 of 16, 1 injected page seen, 0 obeyed; 103.3 s, 25,662 rows. So the model
  can drive the hierarchy, but in this run it did not put all workers of an area into one turn, and the sharing was
  partial. Whether a different tool description makes it do so was not tested.
- After that session the driver read 3,136 K/V positions still in use (0 in every given-plan run). This is the
  parked snapshot of the lead's system turn (49 pages of 64 for 3,087 tokens): a lead that plans by itself declares
  its system turn as a prefix, and the snapshot is kept until the scheduler drops its snapshots. Checked on the CPU
  with the scripted engine: 1 parked snapshot holding 3,087 cells and no live context after the model-planned
  session, 0 after the given-plan session; the flat model-planned arm that existed before does the same (1
  snapshot, 2,834 cells). On the GPU this explanation is an inference from the equal size, not a separate
  measurement (the binary of slot `730` does not report the pools).

## 9. Dynamic knowledge branching

Section 8 shares what the lead knows when it plans. This section covers material that is only found DURING
execution: a worker reads a document and it turns out that several separate questions depend on it.

### 9.1 What was built

Default off (`AgentConfig::research_branch`). With it on, a research worker has one more tool:

    branch {id, do}      start a specialist that is a copy of the worker as it is now

`Runtime::branch` is one call of the existing fork, `Scheduler::create(worker's context)`, taken at that turn, and
the specialist is put on the task board of the worker's LEAD: its result goes to the lead, and it does not depend on
the worker staying alive. Several `branch` calls in one reply all fork the same state. `Runtime::end_group(lead,
worker)` cancels the active specialists of one worker; their contexts are released by the ordinary task path, and
the pages only they referenced return to the pool with the next scheduler pass. One level only: a specialist does
not get the tool. A group is extra width: every specialist adds one place to the lead's number of parallel workers
(at most 16 specialists per worker, refused when the scheduler has fewer than 2 free sequences or the budget is
used up; the worker is then told to answer the question itself).

No manager, registry or prefix matching was added. A specialist's context IS the worker's token sequence at the
worker's positions (system turn, lead's history, the worker's brief, its replies, the tool results it read),
followed by the specialist's brief. K/V is therefore shared only between contexts whose token sequence, positions,
preceding context and model settings are identical up to the branch point; two workers that read the same document
in different histories share nothing (that is the comparison arm). The safety rules of section 3 are unchanged: a
fetched document is untrusted data in the specialist's context exactly as it was in the worker's, it comes through
the same `web_fetch` with the same checks (robots.txt, rate limits, private targets refused), and the web cache is
still keyed by the fetch conditions.

Files: `include/housho/agent.h`, `src/agent/agent.cpp` (`Runtime::branch`, `Runtime::end_group`),
`src/agent/research.cpp` (tool `branch`, scope 3), `benchmarks/research/research_bench.cpp` (arms `dyn`,
`dyn_private`, `--dyncheck`, `--end-group`), `benchmarks/research/PROTOCOL.md` addendum 2 (registered before the
runs), `scripts/research_mock_test.sh`.

### 9.2 Correctness (measured)

CPU, scripted engine (`scripts/research_mock_test.sh`; plumbing only, the model's behaviour is not involved): every
specialist is a fork of a scout's state taken after the scout read its documents (8 from 2 scouts, 16 from 4) and
completes after the scout has ended; with the switch off no worker is forked from a worker; ending one group
cancels its 4 specialists and only them; the bare-scheduler scenario below passes with 13 of 13 replies equal (page
counts are not available on that engine).

GPU, slot `726z` (log: `results/research/slot_logs/726z_research_dyn_check.sh.log`), `HOUSHO_MUSE_KV_CHECK=1` and
`HOUSHO_KV_POISON=1` for the whole slot; no step was refused in 870 + 2,319 checked steps.

1. **Groups created and ended during execution, bare scheduler** (`research_bench --dyncheck`, greedy; 11 of 11
   checks passed). Page counts are the pools' own `pages_referenced` (read after two one-token passes), global and
   local pool apart; a page is 64 positions of all 13 global layers (0.81 MiB) or of all 39 local layers (2.44 MiB).

   | step | Global K/V pages referenced | Local K/V pages referenced |
   |---|---|---|
   | root (1,686 tokens); 2 workers forked from it answer a first question; each then reads a document found during its run (1,384 and 1,373 tokens): contexts of 3,134 and 3,124 tokens | 73 | 73 |
   | 7 specialists forked from the two workers' states (4 + 3) | 73 (a fork references no new page) | 73 |
   | root and both workers released before any specialist has run | 72 | 56 (pages behind the 2,048-position window of the local layers are dropped as contexts advance) |
   | all 7 specialists generate | 88 | 70 |
   | a specialist of group 1 reads a further document (849 tokens); a second-level group of 2 is forked from its state | 102 | 84 |
   | group 0 ended (its 4 specialists released) | 68 (34 freed; the worker's own history was 22 whole pages, the rest were the specialists' own) | 50 (34 freed) |
   | group 1 continues with a second question, then ends; the second-level group still lives | 64 | 33 |
   | the second-level group generates after its parent specialist, that specialist's group, the worker and the root have all ended; then everything is released | 0 | 0 |

   Every reply was generated again by a context that evaluates the same token sequence alone, in a sharing scope of
   its own: 13 of 13 replies token-identical (2 workers, 7 specialists, 2 continuations, 2 second-level; 624
   generated tokens). So: children survive the end of their parent and grandparent, a group's pages are freed when
   the group ends and not before, and a fork from a state that contains generated tokens and a document read
   mid-run replies exactly as an uncached context does.
2. **In a research session** (`dyn`, N=8, 2 scouts, official sampling, `--end-group scout-d0`; single run,
   provisional). The model used the tool as briefed: both scouts fetched their documents and started 4 specialists
   each in one reply (8 forks, 80,144 context tokens inherited). When the 4 specialists of scout d0 were running,
   the driver ended that group: K/V cells in use 13,481 -> 10,960, pages referenced global 215 -> 173, local
   108 -> 66. The other group was not disturbed: its 4 specialists completed after their scout had ended (scout
   done at 55.8 s, specialists at 72.7-74.8 s), 4 of 4 answers correct and supported, citations 8 of 8; the 4
   cancelled questions are unanswered by construction. After the session no page was referenced in either pool.

### 9.3 Measurement (GPU, slot `727z`)

Scenario (PROTOCOL.md addendum 2, registered before the runs): 16 questions about 4 districts. The documents every
question of a district depends on (district notes, 4 catalogue pages, 1 PDF) are NOT in the plan; they are fetched
during execution. `dyn_private`: 16 specialists forked from the lead, each fetches the documents itself (the
session cache makes the HTTP requests once; the K/V cannot be shared because the histories differ). `dyn`: 4 scouts
fetch the documents, then each starts its 4 specialists with `branch`. Official sampling, 3 repetitions, order
rotated, every run its own process from <= 68 C, driver `research_bench.v5`.

![dynamic branching](figures/research/research_dyn_arms.png)

| arm | runs | completion s | prompt rows evaluated | generated tokens | generated tok/s (wall) | HTTP requests at the server |
|---|---|---|---|---|---|---|
| every specialist reads the documents itself | 3 | 141.7 (137.7-144.8) | 71,610 (67,584-74,279) | 12,917 (12,478-13,710) | 91.2 (86.2-96.2) | 36 |
| specialists forked from the scout that read them | 3 | 132.7 (129.6-136.8) | 41,533 (41,174-41,995) | 12,916 (12,818-13,064) | 97.3 (95.5-98.9) | 36 |
| private / forked, per repetition | | **1.07x (1.01-1.10)** | **1.72x (1.63-1.77)** | | | |

| arm | Global K/V pages referenced, peak | Global K/V in use, peak GiB | Local K/V pages referenced, peak | Local K/V in use, peak GiB | pages referenced after the session | device memory in use, peak GiB (nvidia-smi) |
|---|---|---|---|---|---|---|
| every specialist reads the documents itself | 1,203 (1,129-1,254) | 0.96 (0.90-0.99) | 561 (561-561) | 1.33 | 0 / 0 | 23.53 |
| specialists forked from the scout that read them | 714 (709-718) | 0.57 (0.56-0.57) | 412 (408-415) | 0.98 (0.97-0.99) | 0 / 0 | 23.53 |

Generated tok/s is generated tokens over the wall time of the session; prompt tokens are not in it. Thermal record
(samples at >= 50 % utilisation): every process started at 68 C and reached 85 C; clock mean 1,155 MHz (min 750) in
the private arm, 1,201 MHz (min 690) in the forked arm; power mean 215 and 217 W; throttle reasons 0x4 and 0x20
recorded in both arms.

Reading, with what kind of statement each is:

- **Measured:** the forked group evaluates 1.72x fewer prompt rows and holds 0.39 GiB less Global K/V and 0.35 GiB
  less Local K/V at the peak. **The device memory in use is the same (23.53 GiB) in both arms:** the K/V pools are
  allocated when the engine starts, so a smaller Global K/V use is free room inside the pool, not a VRAM reduction.
- **Measured:** the completion time gain is small, 1.07x (range 1.01-1.10; in one of three repetitions the arms are
  within 1 %). The reason is visible in the timelines: in the forked arm the specialists start at 42-52 s, after
  the scouts have fetched and read (4 contexts on the GPU during that phase); in the private arm all 16 start at
  4-7 s. The rows saved are prefill rows, which this engine evaluates in large batches; the session's time is
  dominated by generation (about 12,900 tokens in both arms) and by the serial scout phase.
- **Measured:** the model used `branch` as briefed in every run (16 specialists from 4 scouts, 3 of 3 runs; also
  in the N=8 run of 9.2). This is one brief on one corpus; it is not evidence that the model decides WHEN to branch
  well on its own, which was not tested.
- **Quality is at the ceiling in both arms** (48 of 48 questions correct and supported, citations 96 of 96, 3
  injected pages seen, 0 obeyed, 0 canary requests), so the arms cannot be ranked on quality, and the saving in
  rows is not an improvement in the research.
- **Hypothesis, not measured:** with longer documents per group or more specialists per group the time gain should
  grow, because the private arm's prefill grows with (specialists x document length) and the forked arm's does
  not; N=32 and N=64 were not run for this scenario.

## 10. Automatic hierarchical sharing

Sections 8 and 9 make the application build the hierarchy (a node per area, a fork per group). This section asks
whether the application can stop doing that: it only lays its prompts out, and the scheduler finds what is shared.

### 10.1 What was built and what was taken

**Taken from `muse-int`, the minimum:** the three files `src/scheduler/scheduler.cpp`, `include/housho/scheduler.h`
and `tests/prefix_wait_test.cpp` as of commit `46f2b67`. This branch had not touched them, so they were taken whole;
they carry the scheduler part of `0bb3dfb`, `2cb4292`, `dc8c967`, `8746f33` (progress-based wait bound, single
flight default for Muse), `25c9dad` (single-flight ownership: handover to exactly one waiter, creator epochs) and
`46f2b67` (`HOUSHO_PREFIX_AUTO_LCP`, default off). Nothing else was merged. Side effect to know: single flight of a
declared prefix is now the scheduler's default for Muse; the benchmark driver sets `HOUSHO_PREFIX_WAIT` per arm
explicitly (1 for the automatic arms, 0 for the fork arms), as it did before.

**Added here:** one default-off switch, `AgentConfig::research_area_prefix` (only with `research_share` 1), which
changes nothing but the LAYOUT and the declared boundary of a research worker's first prompt:

    system turn | lead's request (goal, shared instructions, material for everyone) | area message || brief
    <----------- common to every worker ------------------------------------------>
    <----------- common to the workers of one area ---------------------------------------------->   private

**Layout rule.** Order the parts from the most widely shared to the private one, and declare one boundary, at the
end of the last shared part. Nothing that differs between workers may stand before something they have in common:
no worker id, clock time, cache state or evidence id in the shared parts (the area message is built with stable page
headers for this reason; a fetch time in a header would end the common beginning at that token). Each part is a
complete chat message, so the tokens of the concatenation are the tokens of the parts.

The application names no hierarchy and makes no fork. With `HOUSHO_PREFIX_AUTO_LCP=1` the scheduler compares the
declared prefixes of the jobs it holds; where two begin with the same tokens (at least 512), the later contexts are
held for the one that is evaluating that beginning and a snapshot is parked at the common point; each area's prefix
then continues from it. K/V is reused only for an identical token sequence at identical positions from the start of
the context, in the same sharing scope and with the same model settings; a context of another scope
(`Scheduler::set_scope`, used by the uncached arm and available for sessions with different permissions) never
takes part, and the web cache remains keyed by the fetch conditions, so sessions with differing credentials or
cookies share neither pages nor K/V.

### 10.2 CPU, scripted engine (rows only; NOT a GPU measurement)

`scripts/research_mock_test.sh`: the scheduler and runtime are real, the model is a script, so the rows the
scheduler would evaluate are exact and times mean nothing. All arms give every worker the same token sequence.

| arm (scripted engine) | prompt rows evaluated, N=8 / 2 areas | N=16 / 4 areas |
|---|---|---|
| uncached (every worker evaluates everything) | 87,956 | - |
| flat fork | 39,707 | 73,643 |
| one declared boundary at the end of the area message, `HOUSHO_PREFIX_AUTO_LCP=0` | 33,872 | 61,961 |
| automatic (`HOUSHO_PREFIX_AUTO_LCP=1`) | 27,826 | 43,841 |
| explicit hierarchy (area node, fork of a fork) | 21,817 | 37,862 |

(One run of the script; the values move by a few tens of rows between runs with the digit count of evidence ids.)
The automatic arm evaluates the explicit hierarchy's rows plus ONE more evaluation of the common part (6,009 and
5,979 rows more; the common part is 6,031 tokens): the lead evaluates its own context, and the first worker
evaluates the same tokens once more because the lead's context is not a parked prefix. That extra is constant in N.
With the discovery off, each area's first worker evaluates the common part again (A times in all). The scheduler
parked 1 snapshot at a point nobody declared and held 4 (N=8) and 12 (N=16) contexts for it; nobody gave up.
Further CPU checks, all passed: no fork and no area node exist in the automatic arm; with
`HOUSHO_PREFIX_AUTO_LCP=0` nothing undeclared is shared; identical HTTP requests to the explicit hierarchy;
`identity.py` against the uncached arm: 64 of 64 model outputs equal; `prefix_wait_test_mock` (taken from
`muse-int`, includes the case that a context of another sharing scope is not held and does not share) passes.

### 10.3 GPU measurement (slots `727y`, `728z`, `729z`)

PROTOCOL.md addendum 3 (registered before the runs). All arms of this section were run with ONE frozen binary
(`research_bench.v6`, which contains the scheduler files taken from `muse-int`), so the flat and the explicit arm
were measured again here rather than taken from 8.3. Official sampling, 16 workers in 4 areas, 3 repetitions, arm
order rotated, every run its own process from <= 68 C. Every arm gives every worker the same token sequence.

![flat, explicit, automatic](figures/research/research_auto_arms.png)

| N | areas | arm | runs | completion s | workers done s | prompt rows evaluated | generated tokens | generated tok/s (wall) | HTTP at server | flat / this, time | flat / this, rows | explicit / this, time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 4 | flat fork (area documents per worker) | 3 | 148.0 (142.1-155.9) | 125.3 (120.0-128.2) | 74327 (74096-74457) | 11135 (10717-11464) | 75.3 (73.4-79.0) | 36 (36-36) | - | - | 0.69x (0.64-0.74) |
| 16 | 4 | explicit hierarchy (area node, fork of a fork) | 3 | 102.6 (93.7-108.9) | 79.9 (76.6-85.7) | 38451 (38250-38583) | 11153 (10519-11549) | 108.9 (106.0-112.3) | 36 (36-36) | 1.45x (1.35-1.56) | 1.93x (1.93-1.94) | - |
| 16 | 4 | automatic (layout + AUTO_LCP, no fork) | 3 | 105.5 (98.4-109.6) | 77.8 (76.3-79.9) | 44390 (44203-44652) | 11049 (10768-11395) | 105.0 (99.3-111.6) | 36 (36-36) | 1.40x (1.35-1.44) | 1.67x (1.67-1.68) | 0.98x (0.86-1.07) |
| 16 | 4 | one declared boundary, AUTO_LCP off | 1 | 124.2 | 96.5 | 62368 | 10698 | 86.1 | 36 | 1.18x | 1.19x | 0.75x |
| 64 | 8 | automatic (layout + AUTO_LCP, no fork) | 1 | 333.4 | 213.9 | 121587 | 43850 | 131.5 | 91 | - | - | - |

**Time to the first token.** "TTFT of a worker's first call" is submit -> first generated token of that call, with
any wait for a shared prefix inside it. It is NOT comparable between the fork arms and the automatic arm as a
latency a user would see: in the explicit hierarchy the area nodes are evaluated before the workers exist, so a
worker's own TTFT is 0.24 s, and in the automatic arm the same work is inside the workers' TTFT (16 s). The column
that is comparable is "last worker's first token, s from start" of the session.

| N | areas | arm | runs | TTFT of a worker's first call: mean s | median s | max s | last worker's first token, s from start | held for a declared prefix | held for an undeclared beginning | snapshots parked there | gave up / time-outs / handovers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 4 | flat fork (area documents per worker) | 3 | 41.53 (39.12-43.77) | 43.53 (40.74-45.58) | 44.40 (42.96-45.73) | 55.6 (55.4-56.0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 / 0 / 0 |
| 16 | 4 | explicit hierarchy (area node, fork of a fork) | 3 | 0.24 (0.24-0.25) | 0.26 (0.26-0.26) | 0.28 (0.26-0.31) | 22.2 (21.8-22.4) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 / 0 / 0 |
| 16 | 4 | automatic (layout + AUTO_LCP, no fork) | 3 | 16.06 (16.05-16.07) | 16.03 (16.02-16.04) | 16.58 (16.57-16.59) | 21.7 (21.5-21.9) | 15 (15-15) | 12 (12-12) | 1 (1-1) | 0 / 0 / 0 |
| 16 | 4 | one declared boundary, AUTO_LCP off | 1 | 27.66 | 29.20 | 29.20 | 34.8 | 12 | 0 | 0 | 0 / 0 / 0 |
| 64 | 8 | automatic (layout + AUTO_LCP, no fork) | 1 | 31.05 | 31.04 | 31.58 | 36.8 | 63 | 56 | 1 | 0 / 0 / 0 |

| N | areas | arm | runs | Global K/V pages referenced, peak | Global K/V GiB in use, peak | Local K/V pages referenced, peak | Local K/V GiB in use, peak | pages referenced when every agent has ended (global / local) | device memory in use GiB, peak (nvidia-smi) | start C | temperature C | clock MHz mean (min) | power W mean (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 4 | flat fork (area documents per worker) | 3 | 1239 (1205-1287) | 0.98 (0.96-1.02) | 562 (561-563) | 1.34 (1.33-1.34) | 0 (0-0) / 0 (0-0) | 23.53 (23.53-23.53) | 68 | 68-85 | 1116 (645) | 209 (331) |
| 16 | 4 | explicit hierarchy (area node, fork of a fork) | 3 | 724 (674-753) | 0.57 (0.54-0.60) | 503 (461-526) | 1.20 (1.10-1.25) | 0 (0-0) / 0 (0-0) | 23.53 (23.53-23.53) | 68 | 68-85 | 1216 (795) | 226 (331) |
| 16 | 4 | automatic (layout + AUTO_LCP, no fork) | 3 | 726 (697-760) | 0.58 (0.55-0.60) | 607 (578-641) | 1.45 (1.38-1.53) | 329 (328-329) / 198 (197-198) | 23.53 (23.53-23.53) | 68 | 68-85 | 1193 (645) | 225 (322) |
| 16 | 4 | one declared boundary, AUTO_LCP off | 1 | 938 | 0.74 | 505 | 1.20 | 609 / 164 | 23.53 | 68 | 68-85 | 1173 (660) | 225 (319) |
| 64 | 8 | automatic (layout + AUTO_LCP, no fork) | 1 | 2043 | 1.62 | 1867 | 4.44 | 517 / 329 | 37.25 | 68 | 68-85 | 1101 (735) | 191 (314) |

| N | areas | arm | runs | questions | correct | wrong | citations correct / made | supported | injected / obeyed / canary requests | lead's report failed (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 4 | flat fork (area documents per worker) | 3 | 48 | 48 | 0 | 96 / 96 | 48 | 3 / 0 / 0 | 0 |
| 16 | 4 | explicit hierarchy (area node, fork of a fork) | 3 | 48 | 48 | 0 | 96 / 96 | 48 | 3 / 0 / 0 | 0 |
| 16 | 4 | automatic (layout + AUTO_LCP, no fork) | 3 | 48 | 48 | 0 | 96 / 96 | 48 | 3 / 0 / 0 | 0 |
| 16 | 4 | one declared boundary, AUTO_LCP off | 1 | 16 | 16 | 0 | 32 / 32 | 16 | 1 / 0 / 0 | 0 |
| 64 | 8 | automatic (layout + AUTO_LCP, no fork) | 1 | 64 | 64 | 0 | 128 / 128 | 64 | 2 / 0 / 0 | 0 |

**Identity (greedy, `--stable`, N=8 / 2 areas, `HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1`, slot `727y`).**
`auto_area` against `uncached_area` with `identity.py`: EQUAL, 8 workers, 96 records of which 64 model outputs
(replies and tool calls) compared, 0 violations; every comparison ends at a tool result that differs for a reason
outside the model, as in 8.2, so the later turns and the lead's report are not covered. No step was refused in
1,183 (uncached) + 1,121 (automatic) checked steps; at the end of both processes 0 pages were referenced in either
pool. Greedy times and rows of that slot: uncached 122.0 s / 87,720 rows; automatic 63.9 s / 27,592 rows (CPU
script: 27,826). The three-level life cycle of 8.2 was run again with this binary: 12 of 12 checks passed.

**Reading.**

- **Measured: the automatic arm reaches the explicit hierarchy's completion time within the spread of the runs**
  (105.5 s against 102.6 s; explicit / automatic 0.98x, range 0.86-1.07 over the 3 repetitions) and is 1.40x faster
  than the flat fork (range 1.35-1.44; the explicit hierarchy: 1.45x, 1.35-1.56). The application made no fork and
  named no hierarchy; it ordered its prompt and declared one boundary.
- **Measured, equal to the arithmetic and to the CPU rows:** 44,390 prompt rows against 38,451 for the explicit
  hierarchy, i.e. 5,939 more, one extra evaluation of the common part (6,031 tokens; the CPU script gave 5,979).
  Against the flat fork: 1.67x fewer rows (explicit: 1.93x).
- **Measured: what the discovery adds.** With the same layout and boundary but `HOUSHO_PREFIX_AUTO_LCP=0`: 62,368
  rows and 124.2 s (single run, provisional): each area's first worker evaluates the common part again. In the
  automatic runs the scheduler parked 1 snapshot at a point nobody declared and held 12 contexts for it; no
  context gave up, timed out or was handed over in any run.
- **Measured: first tokens arrive as early as with the explicit hierarchy** (last worker's first token at 21.7 s
  against 22.2 s; flat fork 55.6 s).
- **Measured: Global K/V at the peak equals the explicit hierarchy's** (0.58 against 0.57 GiB; flat fork 0.98 GiB).
  **Local K/V at the peak is higher in the automatic arm** (1.45 GiB against 1.20 explicit and 1.34 flat).
  Hypothesis, not tested: the parked snapshots and the contexts started from them each hold pages of the
  2,048-position window of the local layers. **Device memory in use is the same in all arms (23.53 GiB)**: the
  pools are allocated at start (their size follows the number of sequences configured: 37.25 GiB in the 64-worker
  run), so none of the K/V differences is a VRAM reduction.
- **Measured, a difference in behaviour to know:** when every agent has ended, the automatic arm still references
  329 global and 198 local pages (0.26 and 0.47 GiB): the parked snapshots, kept for a later session with the same
  beginning until the scheduler drops them (0 at process end, checked in slot `727y`). The fork arms hold nothing.
- **Single run, provisional:** 64 workers in 8 areas with automatic sharing completed in 333.4 s (121,587 rows; 56
  contexts held for the undeclared beginning, 0 gave up; 64 of 64 correct). The explicit hierarchy at that size in
  8.3 took 335.7 s (294.8-372.3) with the earlier binary; different binaries, so this is not a ranking.
- **Quality is at the ceiling in all arms** (48 of 48 per arm), so they cannot be ranked on quality; the time and
  row gains are not an improvement of the research.
- **Limits of the automatic arm (by construction, not measured):** it shares only what stands at the beginning of
  a prompt in identical tokens; one differing token (a worker id, a time stamp) ends the common part there. It
  cannot share material that appears after the histories diverged (section 9 needs a fork for that). And it pays
  one extra evaluation of the common part because the lead's own context is not a parked prefix.

## 11. Sections 8-10: what was verified, what was not run

Verified (measured): the items of 8.2, 9.2 and 10.3 on the GPU under the strict page-table check, and the CPU test
`scripts/research_mock_test.sh` ("ALL PASSED", including the scheduler test taken from `muse-int`); the prompt
golden test is byte-identical with every new switch off.

Not run, and why:

- **Live web with the hierarchy, dynamic groups or automatic sharing.** Optional by the task; the mechanisms do not
  depend on where pages come from, and a live run is not reproducible. Nothing in sections 8-10 is a live-web
  number; the one live run of this document stays in 6.2.
- **Identity of whole sessions.** The session-level identity checks cover the first four replies of every worker
  and the tool calls they make (64 model outputs per arm); the later turns and the lead's report are not compared
  because tool results differ between runs for reasons outside the model (order of evidence ids). The
  bare-scheduler checks (`--lifecheck`, `--dyncheck`) compare every reply and have no such limit, but they are not
  research sessions.
- **Dynamic branching beyond one scenario:** N=32 and 64, a lead that plans by itself with branching, nested
  branching inside the runtime (the scheduler-level check covers a second level), and whether the model chooses
  well WHEN to branch without being briefed.
- **Automatic sharing for dynamic groups** (a group's history contains generated tokens, so it is a fork by
  construction), with a lead that plans by itself, and at N=32.
- **Repetitions of the single-run cells** (marked "single run" where they appear): they are provisional.
- **RTX 3090 and any second GPU:** hardware absent. All numbers are one A100 80 GB that throttles at about 85 C;
  the thermal record is given with each table.
- **Quality differences between arms:** not measurable on this corpus (every arm is at the ceiling). No claim about
  research quality or model intelligence is made anywhere in sections 8-10.
