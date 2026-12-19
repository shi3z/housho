# Benchmark methodology: official coding-agent benchmarks

Status of this document: the evaluation infrastructure exists and is described here; **no official benchmark
score has been measured yet**. Results, when there are any, go to [`benchmark-results.md`](benchmark-results.md)
and `results/official_benchmarks/`. HOUSHO's own staged software-development benchmark (`benchmarks/swe`,
`results/swe_history/`) is a development benchmark and is never reported as an official one.

What is evaluated is the whole system: the native CUDA engine, the agent runtime (scheduler, context fork,
persistent virtual context, agentic search over archived context, parallel agents), not the model alone.
Model: Qwen3.8 Flash Next, GGUF `UD-IQ4_XS`, one NVIDIA A100 80GB PCIe.

## 1. Benchmarks and what can be run

Facts below were read from the official repositories and pages on 2026-12-20.

| Benchmark | Version | Tasks | Availability | Status here |
|---|---|---|---|---|
| Terminal-Bench | 4.1.0 (tag `v4.1.0`, commit `4070d6ce`) | 66 | Public, Apache-2.0; Harbor dataset `terminal-bench/terminal-bench@4.1.0` | Adapter written; trials not run yet |
| SWE-bench Verified | `SWE-bench/SWE-bench_Verified`, harness `swebench` 5.0.2 | 500 | Public; Harbor dataset `swebench-verified` | Planned through the same adapter; not run |
| SWE-Atlas-QnA-AA | `ArtificialAnalysis/SWE-Atlas-QnA-AA` | 124 (1,306 rubric criteria) | Public, Apache-2.0; graded by an LLM judge (5 votes per criterion) | Not run. The official grading uses a judge model that is not available locally; a score with another judge would not be the official metric |
| Terminal-Bench-Science | 0.1.0 (tag `v0.1.0`) | 70 | Public, Apache-2.0 | Not run |
| Vals Code Migration | v1.1 | 120 CLI + COBOL migrations | Only six sample prompts are public (`vals-ai/code_migration`); the hidden tests are not | **Cannot be evaluated officially.** Not reported |
| FrontierCode-AA | 2.0 | 132 | "The tasks are not publicly released" (Artificial Analysis); no access procedure is published | **Cannot be evaluated.** Not reported |

Notes on the reference conditions:

* Artificial Analysis runs Terminal-Bench 4.1 in its Intelligence Index with mini-swe-agent, at most 500 agent
  steps, upstream task timeouts and resources, 3 repeats, pass@1. Its Coding Agent Index averages 3 attempts per
  task and counts errors, time-outs and refusals as zero.
* Every Terminal-Bench 4.1 task allows the agent 28,800 s (8 h). Verifier limits range from 10 s to 18,000 s;
  tasks ask for 2-16 CPUs and 4-32 GB of memory. All 66 tasks grade in a separate verifier container
  (`environment_mode = "separate"`), binary reward (all checks must pass).
* Three tasks need a GPU inside the task (`fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader`). The only
  GPU of this machine holds the model, so these three cannot run here. In a 66-task score they count as failed;
  the 63-task CPU set (`terminal-bench/terminal-bench-cpu@4.1.0`) is reported separately and labelled as such.
* The Terminal-Bench leaderboard asks for at least 5 trials per task and an unmodified dataset; it is closed to
  community submissions at the time of writing. Numbers produced here are self-reported runs, not leaderboard
  entries.

Known differences from the reference setups, to be stated with every result: local Docker instead of a cloud
sandbox (Harbor does not enforce `storage_mb` with local Docker), a 3.44-4 bit quantised checkpoint, and the
HOUSHO agent instead of mini-swe-agent (except in baseline A).

## 2. Architecture

```
harbor run ... -a housho_harbor:HoushoAgent        (harness: builds task containers, time limits, verifier)
        |  environment.exec(command)                    ^
        v                                               | commands to run, one HTTP long-poll per session
benchmarks/harness/housho_harbor.py  <----------------> housho-serve  (src/server/serve.cpp)
                                                          one Engine, one Scheduler, one copy of the weights
                                                          one Runtime + memory store per session (task)
```

* `housho-serve` loads the model once. Each task is a *session* with its own `Runtime`, its own persistent
  memory directory and its own contexts (KV pages and recurrent-state buffers); all sessions decode through one
  scheduler, so tokens of different tasks share forward passes.
* The agents' tools do not touch the host. `read_file`, `write_file`, `edit_file`, `list_dir`, `run` and
  `run_background` are turned into shell commands (`RuntimeConfig::remote_exec`) that the adapter executes with
  Harbor's `environment.exec` in the task's container. The task container gets nothing from the host: no
  mounts, no Docker socket, no access to other tasks; verifier files are never in it (Harbor bakes them into
  the separate verifier image).
* Admission control: a session reserves as many sequence places as it may have agents; sessions beyond the
  capacity wait in a queue instead of failing.
* Harbor enforces the task's time limit by cancelling the agent; the adapter then cancels the session. Token and
  resource accounting is reported to Harbor about once a minute so that it survives a time-out. A structured
  trace (every command with time, duration, exit status) is written to `agent/housho_session.json` of the trial.
* `POST /v1/chat/completions` is an OpenAI-compatible endpoint on the same engine, for baseline A.

No llama.cpp, GGML, vLLM or PyTorch code is involved; cpp-httplib (MIT) and nlohmann/json are the only
third-party sources and neither is in the inference path.

## 3. Conditions

| | Agent | Context | Search over past context | Agents |
|---|---|---|---|---|
| A | mini-swe-agent (Harbor built-in) on HOUSHO's compatible API | the harness's own | - | 1 |
| B | HOUSHO | fixed budget, plain compaction | no | 1 |
| C | HOUSHO | persistent virtual context (runtime-kept working memory, file pages, adaptive budget, stall detection) | no | 1 |
| D | HOUSHO | as C | yes (`mem_*` tools) | 1 |
| E, F, G, H | HOUSHO | as D | yes | up to 2, 4, 8, 16 |
| I | HOUSHO | as D | yes | decided by the runtime |

Same checkpoint, quantisation, GPU, tasks and task time limits in every condition. Generated tokens, tool calls
and time are summed over all agents of a trial. Two comparisons are planned: equal token budget per task, and
equal wall-clock time. No embedding retrieval is used anywhere.

## 4. Task subsets

Fixed before any trial ran, in [`benchmarks/terminal_bench/subsets.json`](../benchmarks/terminal_bench/subsets.json):
the 63 CPU tasks are ordered by `sha256("housho-tb41-subset-v1:" + task name)`; the smoke test is the first 5,
the preliminary evaluation the first 20. The final evaluation is all 66 tasks, 3 trials each (198 trials).
Agent development uses `benchmarks/swe` and `benchmarks/projects`, not the official tasks.

## 5. Metrics

Per trial: reward, wall-clock time, prompt and generated tokens (lead and workers), tokens by purpose (code,
planning, tool calls, coordination, memory, discarded, rewritten), tool execution time, forks and tokens
inherited by fork, compactions, page statistics of the virtual context, device energy (board power integrated
at 4 Hz). Per run: accuracy, solved tasks per hour, GPU-seconds and energy per solved task, VRAM by concurrency.
Device-wide counters overlap between concurrent sessions and are only summed per run, never per trial.

## 6. Reproduction

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DHOUSHO_REFERENCE_BACKEND=OFF
cmake --build build-native -j --target housho-serve
build-native/housho-serve --model <gguf> --seqs 24 --ctx-per-seq 32768 --port 8088 --data results/official_benchmarks/serve &

uv tool install harbor==0.30.0
git clone --depth 1 --branch v4.1.0 https://github.com/harbor-framework/terminal-bench terminal-bench-4.1.0
PYTHONPATH=benchmarks/harness harbor run -p terminal-bench-4.1.0/tasks -i <task> \
    -a housho_harbor:HoushoAgent -m housho/qwen3.8-flash-next-iq4xs --ak server=http://127.0.0.1:8088 --ak mode=D -n 1 -k 1
```

A single instruction can be tried without Harbor in a throw-away container with
`benchmarks/harness/run_local_task.py` (development only).
