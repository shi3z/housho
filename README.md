# HOUSHO (鳳翔)

A single-process, native runtime for multi-agent LLM work: one model instance, one inference scheduler, shared
prefix memory, and (in progress) persistent agentic context memory.

**Status: early.** Phases 1-3 of the plan are implemented and measured; the agent runtime, persistent memory and
Engramer integration are not written yet. The 400 tok/s target is **not** reached: see the numbers below.

Target model: Qwen3.8 Flash Next, UD-IQ4_XS GGUF, on one NVIDIA A100 80GB. Backend: llama.cpp, branch
`qwen3.8-flash-next` of `unslothai/llama.cpp` (commit `6c5afc86a`), linked as a library and not modified.

## What exists

| Part | Where | State |
|---|---|---|
| Engine: one model, one context, loaded once | `src/inference` | working |
| Scheduler: continuous batching, chunked prefill, priorities, cancel, pause, resume | `src/scheduler` | working |
| Logical contexts: fork, release, prefix snapshots with LRU eviction | `src/scheduler` | working |
| Telemetry: per-step trace, NVML memory and utilisation | `src/telemetry` | working |
| Correctness tests against clean execution | `tests/test_correctness.cpp` | 27 checks pass (per-sequence KV) |
| Scaling benchmark | `benchmarks/bench_scaling.cpp` | working |
| Agent runtime, tools, persistent memory, Engramer | `src/agent`, `src/memory`, `src/engramer` | not started |

## Measured so far

One A100 80GB, 1,047-token shared prefix, eight different coding tasks cycled over the agents, 256 generated tokens
per agent, greedy. "Steady" counts generated tokens over the interval in which all agents decode; prompt tokens are
never counted. Raw records: `results/scaling_split_fork.jsonl`, `results/scaling_split_none.jsonl`.

| Agents | Steady decode tok/s | End-to-end tok/s (forked prefix) | End-to-end tok/s (no sharing) | Per-agent tok/s | ITL p95 ms | Max TTFT s (fork / none) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51.6 | 50.7 | 40.1 | 51.6 | 19.6 | 0.11 / 1.3 |
| 2 | 81.2 | 78.4 | 50.2 | 40.2 | 25.3 | 0.24 / 3.7 |
| 4 | 112.4 | 107.3 | 53.8 | 28.0 | 37.7 | 0.44 / 9.6 |
| 8 | 136.2 | 129.0 | 56.5 | 17.0 | 60.8 | 0.87 / 21.2 |
| 16 | 175.5 | 162.0 | 53.9 | 10.9 | 98.4 | 2.0 / 50.8 |
| 32 | 212.7 | 189.7 | 52.5 | 6.6 | 166.7 | 4.6 / 111.4 |
| 48 | 234.2 | 199.9 | - | 4.8 | 256.7 | 8.5 / - |
| 64 | 245.2 | 205.6 | - | 3.8 | 314.0 | 12.4 / - |

- Decode step time is about `18 ms + 3.6 ms x agents`, so batching alone saturates near 280 tok/s. Reaching 400
  needs a lower per-token cost inside the backend (MoE dispatch is the first suspect; not profiled yet).
- Sharing the prefix by fork raises end-to-end throughput at 32 agents from 52.5 to 189.7 tok/s, because 33,504
  prompt tokens are not evaluated again.
- The stock `llama-batched-bench` reports 283 tok/s at 32 sequences with the same context length, but it decodes 32
  copies of the same sequence. With identical tasks HOUSHO measures 224 tok/s, with different tasks 213.

## Correctness findings

- Fork and snapshot reuse are **bit-identical** to a clean context holding the same tokens, when batch boundaries
  are the same (`tests/test_correctness.cpp`, sections 2 and 3).
- The backend is not invariant to batch boundaries: one sequence whose prefill is merely cut at different places
  differs by a mean of 0.14-0.27 logits (max 1.2) (`tests/probe_noise.cpp`). Sequences decoded together are compared
  against this floor, not against zero.
- `kv_unified=1` (one KV buffer for all sequences, forks share cells by reference) is **not correct** for this model
  once sequences diverge: the backend's block-sparse attention maps cells to blocks by position per stream, so two
  sequences at the same positions overwrite each other's block table
  (`llama_memory_hybrid_idx_context::set_input_qsa`). HOUSHO therefore runs with per-sequence KV streams; a fork
  copies the parent's stream on the GPU and evaluates nothing.
- With per-sequence streams the backend packs only consecutive sequence ids into one forward pass. The scheduler
  orders every batch by sequence id; keeping the decoding contexts contiguous when agents idle is not done yet.

## Native engine (separate from the results above)

The numbers above come from the old llama.cpp-based backend. A from-scratch engine lives in `src/native`: own GGUF
reader, CPU reference of the model, CUDA kernels for the A100, tokenizer and chat template; no llama.cpp or GGML code
in the library or in the binaries built on it. The agent runtime (scheduler, agent control, memory, tools) now also
builds on it (`housho_rt_native`) and passes its own tests with the real model. The software-development benchmark
has not been repeated on it yet, so the old backend stays in the repository. Results of the two are kept separate.

- [Memory layout, recurrent state, prefill, many agents](docs/native-memory-and-agents.md) (2026-12-19/20):
  - IQ3_S expert matrices are read as stored (3.4375 bits/weight) inside the Tensor Core kernel, bitwise equal to
    the 4-bit expansion: engine allocation 68.27 -> **60.21 GiB**.
  - Recurrent state per sequence 112.5 -> **58.6 MiB** (float16 delta-net matrices, float32 update). Against a
    one-bit perturbation of the float32 state, float16 storage differs by 1.2-4x in KL and less than 0.4% in
    perplexity over 6,144 tokens of code, English and Japanese; retrieval and two-hop questions at 3,700 tokens
    score 60/96 with either format. bfloat16 and int8 were measured and rejected. The default is provisional until
    the software benchmark has been compared.
  - States leave the GPU for pinned host memory only when a buffer is needed; fork shares K/V pages and the state
    snapshot (fork call 23-32 us, 58.6 MiB copied at the child's first step).
  - Prompt evaluation in runs of one sequence: 25.7 -> 626 tok/s (runs of 128) and 746 tok/s (runs of 1,024),
    bitwise equal to token-by-token evaluation.
  - Generated tokens/s, prompt tokens never counted: 313 / 416 / 476 / 508 / 494 for 64 / 96 / 128 / 192 / 256
    logical agents that generate bursts and wait for tools (128 states on the GPU), and **416.8 tok/s over six
    minutes** with 128 logical agents, GPU thermally throttled at 84 C. Limits of this result: synthetic agents,
    contexts below 768 positions, greedy decoding. 800 and 1,000 tok/s are not reached.
  - Runtime scheduler on the native engine, agents forked from a 1,047-token prefix, 256 tokens each: 25.9 tok/s for
    1 agent, 252 for 16, 338 for 32, 454 for 64 (inter-token latency p50 39 / 65 / 95 / 141 ms).
- [Native CUDA engine: first whole-model version](docs/native-cuda-engine.md): validation against the native CPU
  reference (top-1 equal at 96/96, 93/96, 93/96 positions on code, English, Japanese; batch invariance and fork
  bitwise exact), kernels, the first throughput numbers (277 tok/s sustained for 32 sequences x 4,096 tokens with
  contexts past 2,051 positions).
- [Precision sensitivity](docs/precision-sensitivity.md): one operand at FP16/BF16/INT8, everything else FP32.
- [Native engine correctness](docs/native-engine-correctness.md) (CPU reference against the old backend),
  [measurement files](results/native_cuda/README.md), [expert routing of real text](results/moe_routing/README.md).

![Native engine: memory, agents, prefill](docs/figures/native_scaling.png)

![Stored-state precision](docs/figures/native_state_precision.png)

![Native CUDA throughput, first version](docs/figures/native_cuda_throughput.png)

![Precision sensitivity](docs/figures/precision_sensitivity.png)

## Build

```
cmake -S . -B build -DLLAMA_DIR=$HOME/llama.cpp     # a built tree of the branch above
cmake --build build -j
./build/test_correctness <model.gguf> 0
./build/bench_scaling --model <model.gguf> --unified 0 --share fork --agents 1,2,4,8,16,32
```

Native engine (CUDA 12, no llama.cpp needed for the `*_native` and `native_*` targets):

```
cmake -S . -B build-native -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-native -j
./build-native/test_correctness_native <model.gguf>
./build-native/test_agent_native <model.gguf>
./build-native/native_cuda_agent_bench <model.gguf> tests/data/long_code.tokens --agents 64,128,256 --seconds 90
```

## Known limitations

- No agent runtime, tools, persistent memory or Engramer integration yet.
- 400 tok/s is not reached (245 tok/s at 64 agents).
- Forks copy KV data (per-sequence streams); reference-counted cell sharing is blocked by the backend issue above.
- Per-subsystem VRAM attribution is not reported yet; only process totals from NVML.
- Not tested on any model other than Qwen3.8 Flash Next IQ4_XS.
