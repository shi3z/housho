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
