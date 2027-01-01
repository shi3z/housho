# HOUSHO (鳳翔)

## Benchmark: forgetting vs. compaction (2027-01-01, one synthetic task)

When a conversation outgrows its context limit, the CLI now **forgets instead of compacting**: old, large tool outputs
are moved to files (`~/.housho/forgotten/`) and a one-line pointer stays in context, so the model can `grep` or read them
back when it needs a detail.

**In this task** (10 seeds, synthetic), forgetting kept far more than compaction did. Task: read six 150-line logs (each deleted after reading), then answer three questions — one about a conspicuous
warning line, two about arbitrary rows. Muse Glimmer 1.5 30B (INT4-Q4_K) on one A100 80GB, 10 seeds per arm, context
limit lowered to 14,000 tokens.

| Arm | Conspicuous value | Arbitrary values | GPU busy, 10 runs | Final context (chars) |
|---|---|---|---|---|
| Nothing removed | 9/10 | 20/20 | 224 s | 58,836 |
| Mechanical digest (previous default) | 0/10 | 0/20 | 226 s | 30,527 |
| Summary written by the model | 10/10 | 1/20 | 564 s | 15,053 |
| **Forgetting, with pointers (new default)** | **9/10** | **18/20** | **298 s** | **23,383** |
| Forgetting, without pointers | 0/10 | 0/20 | 276 s | 21,941 |

What this does not show: it is one synthetic task (6 logs, 3 questions), and one where the removed text is easy to `grep`.
**Not tested:** long real conversations, work over many files, and what happens when searching the moved text fails.
What is moved out is chosen by a simple rule (old and large tool output), not by judged importance. With the default `--ctx-limit` of 900,000
tokens it only starts in very long conversations. `HOUSHO_CTX_MODE=compact` restores the previous behaviour.

**The moved files** hold the same text as the conversation, so treat them as equally private. They are written to
`$HOUSHO_HOME/forgotten/<session>/` (default `~/.housho`), files `0600`, directories `0700`. They are **not deleted**
when a session ends (a resumed session still points to them) and there is no expiry; delete a session's directory when you
delete the session. If a file is removed, its pointer leads nowhere and that content is gone from the conversation.
Each pointer carries the date and size of what was moved, and `forgotten/stats.jsonl` keeps them for every file, so it
stays known when and how much was forgotten even if a file is later removed.
`housho-code --forget-stats` prints how often forgetting ran, the files moved, successful and failed reads of them, and
the number and total size of stored files. A "failed read" is only a command on a moved file that failed or printed
nothing: not finding a pointer, or reading the wrong file and answering wrongly, is **not** counted. Session records
(`$HOUSHO_HOME/sessions/`) hold the same text and are owner-only too.

## News

### 2026-12-31 — Autonomous Long-Term Memory & Self-Improvement (`c4e0b16`) + CLI Hardening (`397a811`, `8d39a60`)

HOUSHO now ships an optional, C++17-native **L0–L5 autonomous long-term memory and idle self-improvement stack**
([docs/autonomous-brain-memory.md](docs/autonomous-brain-memory.md)), integrated directly with the existing
`Scheduler`, KV prefix snapshots, `Engrammer` (`AddressPredictor`), and `AgentRuntime` — with **no vector DB, no
embedding model, no external LLM API, and no fine-tuning**. Every subsystem is independently toggleable and
**default OFF** (`agent_prompt_golden` stays byte-identical at `281,788` bytes when off).

- **L2 Episodic Memory (`EpisodicLog`)**: append-only JSONL with pre-write secret scrubbing, O(1) byte-offset index,
  incremental Ruminate cursor, `origin="background"` anti-self-ingestion, and 11 agentic `history_*` search tools.
- **L3 Semantic Memory (`BrainVault`)**: Obsidian-compatible Markdown + `[[wikilink]]` graph, YAML provenance metadata,
  6-state truth guardrails (`hypothesis`/`observed`/`verified`/`disputed`/`obsolete`/`archived`), hardware-aware ranking,
  in-memory inverted index + 2-tier hierarchical index, 10 `memory_*` tools, and **Dream** 8-field falsifiable
  hypotheses locked to `hypotheses/`.
- **L4 Procedural Memory (`SkillStore`)**: versioned `skills/{active,candidates,history,rejected}` with hard security
  guardrails and regression-gated promotion.
- **Preemptible 7-State Sleep Mode (`SleepController`)**: `ACTIVE` / `IDLE` / `REFLECTING` / `RUMINATING` /
  `MEDITATING` / `DREAMING` / `VALIDATING` on the single inference engine (no double-loaded weights) with VRAM, KV,
  GPU-utilization, power, and daily token caps plus instant user-request preemption.
- **Multi-User Isolation, WebUI & 12 Commands**: strict `users/<uid>/{brain,skills,history}` + `shared/` separation
  (4 scopes: `session`/`project`/`user`/`shared`), zero-dependency Memory Dashboard at `/ui/memory`, and 12 slash
  commands (`/reflect`, `/ruminate`, `/meditate`, `/dream`, `/sleep`, `/wake`, `/brain`, `/memory`, `/forget`,
  `/skills`, `/hypotheses`, `/memory-stats`).
- **`cli/housho_code.py` hardening**: full bracketed paste (`ESC[?2004h` / `ESC[200~`…`ESC[201~`, `397a811`) and
  exact-allowlist tool-name normalization with `Permissions` enforcement and `$HOUSHO_HOME/tool_name_rewrites.jsonl`
  audit logging (`8d39a60`).

**Verification & benchmarks (2026-12-31):**

| Benchmark / Suite | Environment | Result |
|---|---|---|
| 10,050-note vault scale (`test_memory_12cases` Case 9) | CPU-MEASURED | load **`2.38 s`**, inverted-index + `[[wikilink]]` search **`0.03 ms`**, hierarchical root index **`222 B`** (`< 2 KiB`) |
| Sleep Mode user preemption (`test_memory_12cases` Case 11) | CPU-MEASURED | **`1.06 ms`** via `Scheduler::cancel()` (`< 50 ms` target) |
| Prefix KV cache reuse after reflection (`scripts/eval_memory_ablation.py`, 3 trials × A–E) | CPU-MEASURED (`housho-serve-mock` + real Muse Glimmer tokenizer & `Scheduler`) | **`93.7%` KV prefix hit (`4,141 / 4,418` tok)** after post-session reflection writes a new note (fixed/dynamic prefix split; `0.0%` before split); mistake recurrence `1.0 → 0.0` in scripted A–E plumbing check. *(Full real-GPU A100 30B quality A/B/C/D/E evaluation is queued for the next idle A100 slot.)* |
| Zero-impact OFF check (`agent_prompt_golden`) | CPU-MEASURED (real Muse tokenizer) | **`281,788` bytes exact match**; `/v1/brain` returns 404 when `--brain` is omitted |
| Automated test suites (`main @ c4e0b16`) | CPU-MEASURED + CUDA 12.9 build | `test_brain` **45/45**, `test_memory_12cases` **32/32**, `test_brain_e2e.py` **30/30**, CLI tests **51/51** (`28 + 7 + 16`), CUDA 12.9 `housho-serve` build **PASS** |
| Production A100 `:8400` (`tc` + `--prefill-policy 3` + 24,000p KV, 11.3 h / 3,582 live reqs; [docs/muse-tc-ops.md](docs/muse-tc-ops.md)) | **MEASURED (GPU 7, A100 80GB)** | TTFT p95 `2.24 s → 1.39–1.46 s`, p99 `11.40 s → 4.09–4.43 s`, prefill `2,237 → 2,670–2,827 tok/s`, `tool_calls_malformed = 0 / 1,227 (0.00%)`, `mem_waits = 0`, `evictions = 0` |

---

HOUSHO is an inference runtime for LLM agents: one process, one model instance on one GPU, one scheduler, and an
agent runtime that owns the agents' state (contexts, forks, prefix snapshots, compaction, tools, memory). The
inference path is HOUSHO's own CUDA engine, written from scratch for the NVIDIA A100: own GGUF reader, own kernels,
own tokenizer and chat format. There is no llama.cpp, GGML, vLLM or PyTorch in the production path; llama.cpp and
PyTorch appear only as numerical references in tests and study notes.

The aim is more solved tasks from the *same* weights through the system around them (contexts that do not thrash,
cheap forks, shared prefixes, many agents on one GPU). Speed is the means, and this README reports what was
measured, including what was not reached.

**Default model since 2026-12-25: Muse Glimmer 1.5 30B** (official INT4 weights as Q4_K GGUF). The earlier model,
Qwen3.8 Flash Next ("Qwen hybrid"), remains a selectable backend; see [Legacy backend](#legacy-backend-qwen-hybrid).
The switch was made by the project owner's decision before every planned verification was complete; what was
outstanding is listed under [Status and known limitations](#status-and-known-limitations) and in
[docs/default-model-switch.md](docs/default-model-switch.md).

How to read the numbers: **MEASURED** = a run on the GPU of the test machine (one run unless a count is given);
**SIMULATED** = a CPU model fed with recorded traces; **ARITHMETIC** = computed from measured sizes. Generated
tokens per second never include prompt (prefill) tokens. Runs on benchmark tasks are **development measurements,
not official scores**. No official benchmark score exists for either model.

## Default model

| | |
|---|---|
| Model | Muse Glimmer 1.5 30B, text model only (the vision encoder and `mmproj` file are not used) |
| File | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 15,686,273,440 bytes; `general.architecture = muse-glimmer` |
| Source | repository `Muse-Glimmer-1.5-30B-GGUF` of the Muse Glimmer 1.5 collection under `meta-models` on Hugging Face, as recorded by the model card shipped with the file |
| Licence of the model | Apache 2.0 with the publisher's usage policy (model card) |
| Structure | 52 dense layers, width 6,656, 32 query heads over 2 K/V heads, SwiGLU; 39 sliding-window layers (window 2,048, RoPE) and 13 full-attention layers; 27,853,389,824 text parameters; every linear layer is Q4_K |
| Default location | `~/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |

The study notes that these facts come from (`muse-study/official-model.md`) are kept outside the repository; the
facts used by the engine are checked at load time by `muse_config_check`.

What a Muse session gets when it names nothing ([include/housho/default_model.h](include/housho/default_model.h),
`/v1/stats` reports the values of a running server):

| Default | Value | Where it comes from |
|---|---|---|
| Model file | `--model`, else `$HOUSHO_MODEL`, else the default location above | `default_model.h` |
| Backend, chat format, stop tokens | `MuseGpu`, Muse message format, `<\|eot\|>` / `<\|end_of_text\|>` | the file's `general.architecture` |
| Sampling | temperature 1.0, top_p 0.95, top_k 64 (official) | the file's `general.sampling.*` |
| Reasoning | `xhigh` = "Reasoning strength: 512", the official template's default | chat template |
| Kernels | Tensor-Core linears (`tc`, `tile` layout), `fast` attention, ring K/V on | as `muse-int` defines them, [switches](#switches) |
| Positions per sequence | 65,536 (`--ctx-per-seq`) | `default_model.h` |
| Agent context budget | 48,000 tokens (12,000 when a sequence has fewer than 65,536 positions) | `default_model.h`; **from development measurements**, see below |

The 48,000-token budget replaces the 12,000 that the agent runtime inherited from the earlier model. MEASURED with
8 concurrent agents, one run at 12,000 and four at 48,000: evaluating prompt rows again after a compaction took
25.4 % of the wall time at 12,000 and 4.1–7.8 % at 48,000 (7.2 % and 7.8 % in the two runs without `stall_append`).
It is not a controlled pair: the 48,000 runs also set `compact_target` 0.25 and `stable_prefix`, which are not
defaults ([status document](docs/muse-glimmer-status.md), section 4.7).

## Requirements

- Linux, CMake 3.20 or newer, a C++17 compiler with OpenMP (tested: g++ 13.3), a CPU with AVX2, FMA and F16C
- CUDA 12 toolkit with NVML (tested: CUDA 12.9, driver 580.95.05)
- One NVIDIA A100 80GB (the kernels target SM80; nothing else has been tested)
- For agent runs: Docker; for benchmark tasks: Harbor 0.30.0 and the task repositories
- No llama.cpp. (`-DHOUSHO_REFERENCE_BACKEND=ON` builds the historical llama.cpp-based comparison tools when a
  llama.cpp tree is present; it is off otherwise, see [docs/BUILD.md](docs/BUILD.md).)

## Build

```
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-native -j
```

CPU tests (no GPU; the model files are read for their tokenizer and metadata only):

```
M=~/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
./build-native/muse_config_check $M
./build-native/chat_format_test $M tests/data/chat_format_cases.json
./build-native/agent_prompt_golden $M tests/data/agent_prompts_muse.golden
./build-native/sampler_test && ./build-native/native_q4k_test
./build-native/sched_policy_test $M && ./build-native/prefix_wait_test_mock $M
scripts/check_tokenizer_muse.sh $M build-native
scripts/serve_mock_test.sh $M build-native 8190          # the server's HTTP paths on a scripted engine
```

GPU checks (`muse_cuda_check`, `muse_kv_ring_check`, `muse_grid`, `sched_resume_check`, ...) are run from the slot
scripts in `scripts/gpu_slot/int/`, which record temperature and clock with every result.

## Quick start

Serve. Without `--model` the default model is loaded:

```
HOUSHO_NATIVE_KV_GIB=48 ./build-native/housho-serve --seqs 48 --port 8088 --data serve-data
curl -s http://127.0.0.1:8088/v1/stats | python3 -m json.tool | grep -E 'architecture|default_'
```

`HOUSHO_NATIVE_KV_GIB` is the K/V pool on the GPU (default 8 GiB, a setting kept from the earlier runtime; the agent
measurements below used 48). `--seqs` is the number of sequences, `--snapshots` (default 4) of them hold shared
prefixes.

A request (OpenAI-style chat completions; `session_id` keeps the context on the GPU, `fork_from` copies one):

```
curl -s http://127.0.0.1:8088/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a function that reverses a string."}],
  "max_tokens": 400, "reasoning_effort": "low"}'
```

Sampling defaults to the official values; `temperature`, `top_p`, `top_k`, `seed`, `tools` and `stream` are
accepted. `"temperature": 0` is greedy.

An agent run in a throw-away Docker container (no host mounts, no network by default):

```
PYTHONPATH=benchmarks/harness python3 benchmarks/harness/run_local_task.py --image python:3.12-slim \
    --instruction "Create /app/fib.py that prints the first 20 Fibonacci numbers." --check "python3 /app/fib.py"
```

Benchmark tasks through Harbor (starts its own `housho-serve` unless one is listening on `$PORT`; `default` = the
default model). The configuration of the 8-agent development measurements:

```
HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48 SERVE_ARGS="--prefill-chunk 1024" \
OPTIONS='{"token_budget":20000}' scripts/run_terminal_bench.sh default pilot D 8 1
python3 scripts/summarize_harbor_job.py results/official_benchmarks/dev_ladder/<job>
```

Full traces under `results/official_benchmarks/` and Harbor `verifier/` directories are never committed.

## housho-code (terminal agent)

`cli/housho-code` is a coding agent for a running `housho-serve`: `-p` (one answer), `-c`/`-r` (continue / resume, with a picker), `--dangerously-skip-permissions`, and it can take over past sessions of Claude Code, Codex and Antigravity (`-r claude:<id>`). See [cli/README.md](cli/README.md).

## Live view

`http://<host>:<port>/ui` shows what the server is doing right now: a cell per sequence (prefill / decode / waiting), tokens per second, K/V and GPU load, the busy contexts and who owns them. Data: `GET /v1/live`. See [docs/live-ui.md](docs/live-ui.md).

## Architecture

![Two backends behind one interface](docs/figures/engine-opt/fig1_architecture.png)

Agents (threads) call the scheduler; the scheduler owns logical contexts, forks, prefix snapshots and continuous
batching and talks to an engine adapter; the adapter talks to a `GpuModel`, chosen by `general.architecture` of the
GGUF file: `MuseGpu` (`muse-glimmer`) or `QwenGpu` (`qwen4exp`). The chat format, the stop tokens, the sampling
default and the reasoning default follow the same key. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/engine-optimizations.md](docs/engine-optimizations.md) section 1.3.

![Layers of Muse Glimmer as the engine sees them](docs/figures/engine-opt/fig2_muse_layers.png)

## Key techniques

Each item links to its section of [docs/engine-optimizations.md](docs/engine-optimizations.md), which gives the
measurement, the verification and the source file of every number.

- **Q4_K with one scale and one offset per 256 weights** (3.2): the official file uses a single scale code per
  block, which allows a simpler exact kernel than generic Q4_K.
- **Fused dequantisation + Tensor-Core GEMM** (3.3, 3.4, 3.5): 4-bit weights stay packed in VRAM and are expanded
  inside the kernel, with a load-time tile layout. All linear layers of a decode step, 64 rows: 638.6 ms → 39.5 ms
  (16.2x) against the first scalar kernels (MEASURED).
- **Batch / chunk bit-invariance** (3.6): a sequence's logits do not depend on what it is batched with or how its
  prompt is chunked.
- **Fast attention** (3.7): byte-identical to the reference kernel; attention of all layers at 64 rows x 2,048
  positions 418.9 ms → 19.9 ms (MEASURED).
- **Paged K/V, copy-on-write fork, prefix snapshots** (3.9) and **ring K/V** (3.10): sliding-window layers keep only
  the window, so a position beyond it costs 13,312 B instead of 53,248 B; sequences of 32,768 positions in a
  61.57 GiB pool: 37 → 124 (MEASURED).
- **Host-RAM tier and eviction** (3.11), **continuous batching with chunked prefill** (3.12), **single-flight
  prefix wait** (3.13, default off).
- **Verification method** (4): an independent FP32 reference, acceptance limits registered before the runs, NaN
  poison, negative controls, identity against clean execution for every reuse optimisation.

![Ring K/V](docs/figures/engine-opt/fig6_ring_kv.png)

## Benchmarks

Hardware: one A100 80GB PCIe, passively cooled, 24 cores, 125.6 GiB RAM. Under sustained load the card reaches
83–84 °C and the driver lowers the clock from 1,410 MHz to 555–1,250 MHz. Every number is therefore marked **COLD**
(started at ≤ 68–70 °C, full clock) or **HOT** (steady state, throttled). One run each unless stated. Source of
this section: [docs/muse-glimmer-status.md](docs/muse-glimmer-status.md) section 4 (logs in `results/muse-int/`),
digested in [docs/engine-optimizations.md](docs/engine-optimizations.md) section 2.

### Pure decode (synthetic: every sequence generates in every step)

Aggregate generated tok/s, COLD, 8 steps per cell, distinct sequences (`*` = the clock dropped during the cell):

| context | 1 row | 8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 37 | 264 | 393 | 557 | 896* | 1,069* |
| 8,192 | 33 | 234 | 346 | 479 | 758* | 886* |
| 32,768 | 24 | 164 | 238 | 306 | 457* (ring) | excluded (does not fit the pool) |
| 65,536 | 18 | 116 | 167 | 206 (ring) | 192 (ring) | excluded (does not fit the pool) |

Sustained, 64 distinct sequences, 360 s without pause, context 2,048 → 5,721: 876 tok/s in the first 30 s, then
**592–650 tok/s HOT** from the second minute on (83–84 °C, 915–1,200 MHz); 652.6 overall. The cold cells are the
ceiling of the kernels; the hot figure is what a long run gets on this machine.

![Pure decode grid](docs/figures/engine-opt/fig4_decode_grid.png)

### Prefill (one sequence, prompt rows per second; slightly throttled, 1,290–1,395 MHz)

| chunk rows | at position 0 | at 8,192 | at 32,768 |
|---:|---:|---:|---:|
| 256 / 512 | 1,595 / 1,656 | 1,005 / 1,004 | 516 / 523 |
| 1,024 / 2,048 | 1,699 / 1,627 | 1,042 / 996 | 549 / 541 |

Filling 0 → 65,536 took 138.6 s (473 rows/s, hot at the end). Inside the scheduler with real agents, HOT:
520–700 rows/s.

![Prefill](docs/figures/engine-opt/fig5_prefill.png)

### Real agent load (development measurements, not official scores)

Terminal-Bench 2.0 pilot tasks through Harbor, official task definitions, limits and verifiers unchanged, mode D,
20,000 generated tokens per session, official sampling, default reasoning; all HOT (84 °C); **one run each**.
Generated tok/s is over the wall time of the job.

| run | agents, context budget | generated tok/s | solved | solved per GPU-hour |
|---|---|---:|---:|---:|
| Muse | 8, 12,000 | 67.8 | 3 of 8 | 8.74 |
| old model | 8, 12,000 | 51.3 | 2 of 8 | 4.13 |
| Muse | 16, 12,000 | 71.5 | 2 of 16 | 4.48 |
| old model | 16, 12,000 | 70.7 | 5 of 16 | 8.99 |
| Muse, four runs (A1, B1, B2, A2) | 8, 48,000 | 61.0 / 59.8 / 63.1 / 62.9 | 4 of 8 in each | 9.98 / 11.05 / 10.64 / 10.55 |

- The outcome against the old model is mixed: Muse is ahead at 8 agents and behind at 16, one run each. Different
  weights, sampling and prompts; these pairs do not establish a difference in solving ability, and **superiority in
  solved tasks per GPU-hour is not established**.
- 16 agents gave no more throughput than 8: 61 % of the wall time was prefill, in mixed steps of 1.14 s during
  which every decoder waits; 12 of 16 sessions hit their time limit.
- The 48,000 budget removes most of the re-prefill, but generated tok/s does not rise (60–63 against 67.8): longer
  contexts cost time in the 13 full-attention layers. The same four tasks were solved in all four runs.
- Trace replay (SYNTHETIC load with the shape of recorded agents, HOT): 133.0 / 158.1 / 187.1 generated tok/s for
  27 / 54 / 108 sessions.

![Real agent load](docs/figures/engine-opt/fig7_real_agents.png)

![Time budget of real-agent runs](docs/figures/engine-opt/fig8_time_budget.png)

### Capacity

- MEASURED, sequences with private pages in a 61.57 GiB pool, ring on: 336 at 8,192 positions, 124 at 32,768, 67 at
  65,536 (151 / 37 / 18 without the ring).
- MEASURED, SYNTHETIC load: **256 logical agents x 8K contexts were accommodated on the GPU** (0 errors, 0 memory
  waits, no eviction, 64.1 GiB process memory) **but not at a practical speed**: 158.7 generated tok/s over 2,518 s,
  0.65 tok/s per agent (p50), 210 of 256 finished inside the 2,500 s limit, TTFT p95 1,316 s; 76 % of the step time
  was prompt rows. A later run with the single-flight prefix wait (log
  `results/muse-int/slot_logs/3s_int_synth256x8k_pfxwait.sh.log`): 256 of 256 finished, 204.7 tok/s, 0.82 tok/s per
  agent (p50), TTFT p95 986 s. Still not a practical speed.
- ARITHMETIC, not measured: an 8K agent with the ring and a shared 2,415-token prefix needs 162 MB; 512 agents =
  83 GB (GPU pool 62 + host 21) fits; 1,024 agents = 166 GB does not fit this host's 125 GB of RAM at 8K.

## Status and known limitations

**Targets that are NOT met** (by measurement only):

- Real agent load 200 / 300 / 400 generated tok/s: **none met**. Measured: 60–72 tok/s with 8–16 real agents;
  130–187 in trace replay.
- Pure decode 800 tok/s HOT: not met (592–650 at 64 rows x 2K–6K; 517 at 128 x 8K). The 400 / 600 / 800 targets are
  met COLD at 2K–8K only. At 65,536 positions: 199–356, not met.
- Prefill 2,000 rows/s: not met (1,595–1,699 cold at position 0, about 1,000 at 8K).
- Re-prefill below 10 % of prompt rows: not met (17–29 % at budget 48,000).
- 256 agents x 8K at a practical speed: not met. 1,024 agents: not attempted.

**Numerical status.** Against the FP32 reference the engine passes on the 34-token and 957-token prompts. On the
2,675-token prompt the **maximum |Δlogit| is 0.488 at position 2,078 against a limit of 0.5: at the acceptance
limit, treated as failing.** Mean 0.00583 (limit 0.015) and top-1 99.9626 % pass. The diagnosed cause is FP16
rounding of stored K and V; a storage with the same 16 bits is proposed, **not implemented and untested**.

![Validation against the reference](docs/figures/engine-opt/fig9_validation.png)

**Ring K/V default.** The ring became the default on 2026-12-25 after the identity checks of the status document's
section 3 passed (bit-identical ring off / on, all 52 layers to 65,536 positions). The status document records the
validation re-run *on that default* as queued; a log committed afterwards
(`results/muse-int/slot_logs/3r0_int_core_ring_default.sh.log`) records it as byte-identical to ring off on all
three prompts. All real-agent measurements above ran with the ring **off**; no real-agent run on the ring default
is reported in the status document.

**Not verified on the merged `main`.** `main` at this state is `muse-int` at `5ad0dc8` merged with the earlier
`main`, plus the default switch. After the merge only CPU builds and CPU tests were run (list and results in
[docs/default-model-switch.md](docs/default-model-switch.md)). **No GPU test was run on the merged tree**: GPU
verification is inherited from `muse-int` at `5ad0dc8`. In particular not run on the GPU: `housho-serve` started
without `--model`; a session on the 48,000 default budget without the other options of the measured runs;
the old model's bit and engine identity on the merged build.

**Outstanding when the switch was made** (owner's decision, 2026-12-25):

- real agents beyond 16 on Muse (24–26 not started; 32 and more not run);
- comparison of reasoning strengths (all runs used the default, `xhigh`);
- 512 agents x 8K with the host tier (queued), 1,024 agents (not attempted);
- solved per GPU-hour against the old model: one run each, mixed outcome, superiority not established;
- 16 agents at budget 48,000, scheduler policies on the GPU (every policy number is SIMULATED), equality of the
  attention workspace and streaming kernels at large sizes, `flash` attention, the K/V precision fix;
- an official benchmark score of any kind.

**Other limitations.**

- The test machine's GPU spends sustained runs thermally throttled (83–85 °C). No limit or safety setting was
  changed. Cold and hot numbers must not be compared with each other.
- The CUDA step graph (`HOUSHO_GRAPH`) is not wired for Muse.
- The thinking budgets of the earlier runtime (`think_budget`, modes R*, RA, DYN*) have no effect on Muse; its
  reasoning is set by the template's reasoning strength only.
- One GPU, one model, one machine: nothing else has been tested.

## Legacy backend (Qwen hybrid)

Qwen3.8 Flash Next (GGUF UD-IQ4_XS; 48 layers, 512 experts, recurrent delta-net layers) was the project's only
model until 2026-12-25. Its code is unchanged and frozen at tag `qwen-freeze-20261224`. It is selected by naming its
file; nothing else changes and nothing is rebuilt:

```
./build-native/housho-serve --model ~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf --seqs 48
HOUSHO_MODEL=~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf ./build-native/housho-serve --seqs 48
```

With that file the runtime uses its previous defaults (ChatML format, greedy decoding, reasoning `low`, context
budget 12,000, 32,768 positions per sequence). Its README, status table and benchmark results are kept in
[docs/legacy-qwen-backend.md](docs/legacy-qwen-backend.md); its result files stay under `results/native_cuda/`,
`results/official_benchmarks/` and `results/moe_routing/`. Headline of that backend, MEASURED: 416.8 generated
tok/s sustained for six minutes with 128 synthetic agents (contexts below 768 positions, greedy, HOT).

## Switches

Everything is an environment variable read by `housho-serve` and the test binaries. Full tables with the
verification status of each value: [docs/engine-optimizations.md](docs/engine-optimizations.md) section 1.5,
[docs/muse-glimmer-status.md](docs/muse-glimmer-status.md) section 2, [docs/muse-scheduler.md](docs/muse-scheduler.md).

| switch | default | other values |
|---|---|---|
| `HOUSHO_MODEL` | Muse Glimmer 1.5 30B at the default location | any GGUF of a known architecture |
| `HOUSHO_MUSE_GEMM` / `HOUSHO_MUSE_TC_LAYOUT` | `tc` / `tile` | `scalar` / `stored`, `both` |
| `HOUSHO_MUSE_ATTN` | `fast` | `ref`; `flash` (experimental, not validated) |
| `HOUSHO_MUSE_ATTN_WS_MB` | 272 | larger, or `auto`, for many rows x long contexts |
| `HOUSHO_MUSE_KV_RING` | 1 | 0: one pool, 53,248 B per position |
| `HOUSHO_NATIVE_KV_GIB` / `HOUSHO_KV_HOST_GIB` | 8 / 0 | K/V pool on the GPU / pinned host tier |
| `HOUSHO_NATIVE_BATCH` | 256 | rows of one step (1,024 in the agent measurements) |
| `HOUSHO_PREFIX_WAIT` | 0 | 1: agents submitted together wait for the shared-prefix snapshot |
| `HOUSHO_DECODE_BATCH`, `HOUSHO_STEP_BUDGET_MS`, `HOUSHO_SCHED_AGING`, `HOUSHO_MAX_ACTIVE`, `HOUSHO_AGENT_TIERS` | off | scheduler policies; CPU-tested, results SIMULATED |
| `HOUSHO_MUSE_KV_CHECK`, `HOUSHO_KV_POISON` | 0 | test modes |
| `HOUSHO_NET_POOL` | unset | explicit Docker subnet per trial ([docs/docker-network-scaling.md](docs/docker-network-scaling.md)) |

## Repository layout

| path | contents |
|---|---|
| `src/native/`, `include/housho/native/` | GGUF reader, tokenizers, CPU references, CUDA engine (`cuda/`: `MuseGpu`, `QwenGpu`, `GpuModel`, K/V manager) |
| `src/inference/` | engine adapter (`engine_native.cpp`), scripted engine for CPU tests |
| `src/scheduler/`, `src/agent/`, `src/memory/`, `src/telemetry/` | scheduler, agent runtime and chat formats, memory store, GPU telemetry |
| `src/server/` | `housho-serve`: sessions, chat completions, ledger, statistics |
| `benchmarks/harness/` | Harbor adapter, client, local task runner, Docker network pool |
| `tests/` | CPU tests, GPU checks, benches; `tests/data/` goldens and traces |
| `scripts/` | launchers, analysis, plots; `scripts/gpu_slot/` the scripts of every GPU run |
| `results/` | logs and summaries of measurements (`muse-int/`, `muse_glimmer/`, `muse-tc/`, `muse-attn/`, `muse-sched/`; old model: `native_cuda/`, `official_benchmarks/`) |
| `docs/` | documents below; `docs/figures/` |
| `macos-muse/` | a separate harness for the model on Apple hardware; not part of the engine |
| `reference/`, `patches/` | the historical llama.cpp-based backend and its one patch |

## Documentation

- [docs/engine-optimizations.md](docs/engine-optimizations.md): results, techniques, verification and failures of
  both backends, with figures (`python3 scripts/plot_engine_opt.py` redraws them on the CPU)
- [docs/muse-glimmer-status.md](docs/muse-glimmer-status.md): status of the Muse backend as written on `muse-int`
- [docs/default-model-switch.md](docs/default-model-switch.md): what the switch changed, what was verified, how to
  revert
- [docs/muse-scheduler.md](docs/muse-scheduler.md), [docs/muse-context-budget-protocol.md](docs/muse-context-budget-protocol.md),
  [docs/muse-stall-append-protocol.md](docs/muse-stall-append-protocol.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/CORRECTNESS.md](docs/CORRECTNESS.md),
  [docs/benchmark-methodology.md](docs/benchmark-methodology.md), [docs/token-ledger.md](docs/token-ledger.md),
  [docs/branch-isolation.md](docs/branch-isolation.md), [docs/docker-network-scaling.md](docs/docker-network-scaling.md)
- [docs/legacy-qwen-backend.md](docs/legacy-qwen-backend.md): the earlier model, its results and its documents;
  [docs/history-llamacpp-backend.md](docs/history-llamacpp-backend.md), [docs/BUILD.md](docs/BUILD.md): the
  llama.cpp-based backend before the native engine

## Licence

HOUSHO's own code is licensed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Bundled third-party
code keeps its own licence (`third_party/cpp-httplib/LICENSE`; `third_party/nlohmann`). Model weights are not part of the repository:
Muse Glimmer 1.5 is published under Apache 2.0 with a usage policy (model card); the earlier model's licence is not
recorded in this repository.
