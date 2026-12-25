# macos-muse: Agent Harness for Running Muse Glimmer on Apple Silicon Macs

Run [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) with
[muse-inference](https://github.com/meta-models/muse-inference) (official inference engine),
providing a coding agent that autonomously performs tasks using tools, plus Terminal-Bench 2.1 integration.
This directory is independent from the CUDA-based HOUSHO (repository root) and serves as the common base for Mac versions.

- Uses official muse-inference as-is (this branch does not modify the inference engine).
- Python uses only standard library (`agent.py`). Harbor is installed in a separate venv for benchmarking.
- Tested environments: M4 Max (40 GPU cores, 128GB), macOS 26.5, Python 3.12, muse-inference 0.1.0rc7.
  M3 Ultra 512GB verified on 2024-12-21.

## Requirements

| | |
|---|---|
| Mac | Apple silicon, macOS 26.2+ (muse-inference requirement) |
| Tools | [uv](https://docs.astral.sh/uv/), git |
| Disk | ~16GB for model (`~/.cache/huggingface`). Additional tens of GB for Docker images if running Terminal-Bench |
| For benchmarking | Docker Desktop (enable Rosetta; task images are amd64) |

## Setup and Launch

```sh
git clone https://github.com/shi3z/housho.git
cd housho/macos-muse

uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install --prerelease=allow "muse-inference==0.1.0rc7"
.venv/bin/muse-inference pull glimmer_1_5        # metal-int4-text, ~16GB. No authentication required

./agent.py -C ~/work/some-project                # Interactive mode. Inference server starts automatically
./agent.py -C ~/work/some-project -p "Fix the tests"   # One-shot mode
```

You can also start the inference server separately (the harness reuses `127.0.0.1:8000` if already running).

```sh
.venv/bin/muse-inference serve --port 8000 --context 131072
curl -s http://127.0.0.1:8000/v1/models
```

| Option / Environment Variable | Description |
|---|---|
| `--effort low/medium/high/xhigh` | Thinking budget. Default: `medium` |
| `--ctx N` | Context length. Default: 131072. Only effective when starting the server |
| `--port`, `--model` | Port, local `.pte` path |
| `--auto` / `--dangerously-skip-permissions` | Skip permission prompts (not a sandbox) |
| `MUSEAGENT_PORT`, `MUSEAGENT_EFFORT` | Benchmark adapter port and effort |

Hardware-specific values (core count, memory, paths) are not hardcoded. Logs are stored in `~/.museagent/` (session and server logs).

## Web UI

![Web UI running a benchmark task: tool calls, the generated graph, the final report with issue/completion times, and live activity on the right](docs/webui.png)

```sh
./webui.py                 # http://127.0.0.1:7860 and the Tailscale address
```

A thin front end over `agent.py`: task list, streaming output, tool calls, approval buttons for bash,
stop, follow-up and mid-task instructions. Conversations are saved in `~/.museagent/web/`.
The right pane shows every running task: phase (prefill / decode / tool), speed, context use and
every generated token, including code and commands being written. muse-inference buffers these
while tools are enabled, so `muse_serve.py` wraps it at runtime to stream them (installed files are
not modified; written against 0.1.0rc7). An already running plain `muse-inference serve` must be
restarted to get this. Writes under `/tmp` do not ask for confirmation.
Extra system prompt instructions set in the UI are saved in `~/.museagent/system_prompt.txt`
and apply to every web task from the next instruction.
Claude Code sessions on this Mac are listed below the web tasks, read-only: conversation, tool calls,
and, while one is working, its new blocks in the right pane. They come from `~/.claude/projects/`
(appended per finished block, so no token-by-token stream or tok/s). Plugin and SDK sessions are
hidden. The logs can contain anything Claude Code saw, including secrets, and are visible to anyone
who can reach the port; `--no-claude` turns this off.
Access requires the token in `~/.museagent/web_token` (created on first start; delete it and restart to
rotate). The sidebar shows a QR code that logs in another tailnet device (needs `segno`:
`VIRTUAL_ENV=$PWD/.venv uv pip install segno`).
Anyone with the token can run commands on this Mac (tasks in auto mode need no approval).
Use `--host` to change the listening address and `--allow-host` for extra host names.

## Running Terminal-Bench 2.1

Harbor 0.30.0 is installed in `bench/.venv`, using official tasks (89 problems), images, verifiers, and time limits.
The agent runs on Mac while file operations and bash execute inside task containers.
Web search tool is disabled.

```sh
cd bench
./run_tb.sh smoke bn-fit-modify                  # Try 1-few tasks: ./run_tb.sh <job_name> <task_name>...
./run_full.sh medium full-medium                 # All 89 tasks (separate job per effort. Can resume with same args)
python3 summarize.py --out out/full-medium full-medium   # Pass/fail, prefill/decode, tokens, Tasks/hour
python3 analyze_timeouts.py full-medium          # Time breakdown for timed-out tasks (includes estimates)
```

- `run_full.sh` removes completed task Docker images (`alexgshaw/*` only) to free disk space (`image_gc.py`). Other images are untouched.
- Maximum runtime for 89 tasks is ~42 hours (sum of time limits). Expected actual runtime is ~10-15 hours (based on M4 Max runs).
- 8 tasks require `memory_mb` of 8192. Ensure Docker Desktop VM has sufficient memory (increase for M3 Ultra).
- amd64 images run via Rosetta, so compilation and computation inside containers is slower than native. Note this when comparing results.
- `summarize.py` reports inference time and container command time separately.

## Dependencies and Reproducibility

| | Version / Source |
|---|---|
| muse-inference | 0.1.0rc7 (PyPI, macOS arm64 wheel). Native worker built from specific ExecuTorch commit |
| Model | `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` `metal-int4-text` (weights not included in this repo) |
| Harbor | 0.30.0 (auto-installed in `bench/.venv`) |
| Terminal-Bench | 2.1 (`harbor download terminal-bench/terminal-bench-2-1`) |
| Docker | Docker Desktop (tested: 29.2.1) |

## Not Included in This Branch

- **Model weights, credentials, execution logs, raw benchmark results.** Excluded via `.gitignore`.
- **Performance analysis/profiling scripts** (DFlash verification length sweeps, instrumented worker builds, roofline, etc.) are managed in a separate repository.
  This branch's harness connects only via `agent.Server` (inference server startup and calls) and `bench/`.
  To reproduce: this directory's `.venv` (muse-inference), Python 3.12, macOS Xcode (only for building instrumented workers).
- Unverified prototypes (Deadline-aware / Progress-aware intervention, Adaptive DFlash patches) are not included until verified.

## How It Works

- Tools: bash / read_file / write_file / edit_file / list_dir / grep / web_search / web_fetch / finish
- Task continues until model calls `finish`. Empty responses are retried; repeated failures are rejected
- Syntax check immediately after writing .py / .js / .json / .html files
- Conversation is append-only. `session_id` preserves server-side KV cache, only prefilling the diff
- When context exceeds 75%, old history is summarized (new session, one-time full re-prefill)

## Reference: M4 Max Measurements

| | Value |
|---|---|
| Server startup | 3-6 seconds |
| Prefill | ~170-215 tok/s (3,000 tokens) |
| Decode (DFlash ON, default) | ~40-60 tok/s (varies by content and concurrency) |
| Decode (`--no-dflash`) | ~23 tok/s |

## M3 Ultra 512GB Measurements (Verified 2024-12-21)

| Configuration | Throughput |
|---|---|
| Single agent (DFlash ON) | **63 tok/s** |
| Single agent (DFlash OFF) | 31 tok/s |
| **8 parallel (recommended)** | **173 tok/s** (22 tok/s/session) |
| 64 parallel (peak) | 276-287 tok/s (4 tok/s/session) |
| **2-server (peak)** | **330 tok/s** (82.5% of 400 target) |

### Optimized Configuration
```sh
# For coding agents (8 parallel, responsiveness-focused)
muse-inference serve --context 32768 --concurrency 64 --no-dflash --helion-attention --device-optimized-linears

# For single agent (DFlash ON for 2x speed)
muse-inference serve --context 32768 --helion-attention --device-optimized-linears
```

### DFlash Usage Guide

| Use Case | Setting | Reason |
|---|---|---|
| Single agent | DFlash ON (default) | 2x faster (63 vs 31 tok/s) |
| 2+ parallel agents | `--no-dflash` | Better batch efficiency |

Details: `PERFORMANCE_ANALYSIS.md`

## M3 Ultra 512GB Optimizations (`m3ultra.py`)

Extended features leveraging 512GB Unified Memory. Compatible with `agent.py`:

```sh
# Single agent (agent.py compatible)
./m3ultra.py -C ~/work/project -p "task"

# Multi-agent (4 parallel)
./m3ultra.py --multi 4 -C ~/work/project

# Thought fork (branch exploration for complex tasks)
./m3ultra.py --fork -p "complex task" -C ~/work/project

# Session pool statistics
./m3ultra.py --stats
```

| Feature | Description |
|---|---|
| `SessionPool` | Manages up to 50 sessions. Releases sessions with longest idle time first |
| `AgentPool` | Runs multiple agents in parallel. Processes tasks from queue |
| `ThoughtFork` | Branches during inference. Explores multiple strategies in parallel, adopts the best |

Benchmark: `./bench_m3ultra.py --sustained 4 --duration 30`

## 別のモデル (.pte) を使う

`./webui.py --muse-port 8010 --model ~/models/muse-glimmer-uncensored-pte/model.pte`

ポートに推論サーバーが居ればそのまま接続し、居なければ `--model` で起動する。`--model` を省くと公式版が起動する。
この uncensored 版 (abliteration 済み。画像入力なし) は `mlx-community/Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit` を
ExecuTorch の `export_dflash` で変換したもの。変換時の注意:

- `--activation-dtype bfloat16` が必須。既定の FP16 だと投機的デコードが生成途中で失敗する。
- この配布の重み名は `export_dflash` の MLX 対応表と一部違い、Q/K の行順も並べ替えが要る
  (ヘッド内の前半・後半を交互に)。修正済みの作業用ソースは `~/.museagent/et-export/executorch`。
