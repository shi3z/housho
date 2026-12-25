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
Markdown report with its sources. Rendering was verified with headless Chrome against `housho-serve-mock` and the
fixture corpus (`scripts/research_ui_test.sh`; screenshots `docs/figures/research/research_ui_running.png`,
`research_ui_done.png`). Unverified: the page against the real model in a browser driven by a person; the
automatic prefix mode from the page.

RESULTS_PLACEHOLDER
