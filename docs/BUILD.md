# Building HOUSHO with the llama.cpp-based backend (historical)

This page describes the first backend, which linked llama.cpp and ran the earlier model (Qwen3.8 Flash Next). The
native engine and the default model (Muse Glimmer 1.5 30B since 2026-12-25) need none of it: see the Build section
of the [README](../README.md).

## Requirements

- Linux, CMake 3.20 or newer, a C++17 compiler (tested: g++ 13.3)
- CUDA toolkit with NVML (`nvml.h`, `libnvidia-ml`) (tested: CUDA 12.9, driver 580.95.05, A100 80GB)
- A built tree of the llama.cpp branch that implements the target model:
  `unslothai/llama.cpp`, branch `qwen3.8-flash-next`, commit `6c5afc86a`, built as shared libraries with
  `-DGGML_CUDA=ON -DBUILD_SHARED_LIBS=ON`
- For the agent `run` tool and the SWE benchmark: Docker and an image with `bash`, `timeout` and Python 3
  (standard library only is enough)

## Backend

HOUSHO links the backend as a library. The stock branch works unchanged:

```
cmake -S . -B build -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build -j
```

The one backend change HOUSHO carries is kept as a patch, not as a fork:

```
git clone https://github.com/unslothai/llama.cpp housho-backend
cd housho-backend && git checkout 6c5afc86a
git apply /path/to/housho/patches/0001-mmq-cap-tile-width-for-expert-matmul.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build --target llama -j
cd /path/to/housho && cmake -S . -B build -DLLAMA_DIR=/path/to/housho-backend && cmake --build build -j
```

The patch does nothing unless the environment variable `HOUSHO_MMQ_ID_J` is set (`HOUSHO_MMQ_ID_J=8` is the
measured setting, see [PERFORMANCE.md](PERFORMANCE.md)).

## Targets

| Target | Needs GPU and model | Purpose |
|---|---|---|
| `test_memory` | no | persistent memory store: addresses, search, traversal, recovery after a torn write |
| `test_correctness <gguf> 0` | yes | batching, fork, prefix snapshots and lifecycle against clean execution |
| `test_agent <gguf> [image]` | yes | agents, tools, memory across compaction, subagents, cancel, sandbox |
| `probe_noise <gguf>` | yes | how much the backend's logits move when only batch boundaries change |
| `bench_scaling` | yes | throughput, latency and VRAM against the number of agents |
| `bench_swe` | yes | staged software project scored by hidden tests |
| `housho-agent` | yes | run one agent on a task from the command line |

## Running

```
./build/test_memory
./build/test_correctness model.gguf 0
./build/test_agent model.gguf my-sandbox-image
HOUSHO_MMQ_ID_J=8 ./build/bench_scaling --model model.gguf --unified 0 --share fork \
    --agents 1,2,4,8,16,32,48,64 --gen 160 --cool 68 --out results/scaling.jsonl
HOUSHO_MMQ_ID_J=8 ./build/bench_swe --model model.gguf --swe benchmarks/swe --out results/swe \
    --conditions A,B,C,D,E --seqs 12 --ctx-per-seq 40960 --budget 10000
./build/housho-agent --model model.gguf --workspace ./ws --sandbox my-sandbox-image "task text"
python3 scripts/plot_results.py        # needs matplotlib; writes docs/figures/*.png
```

`--unified 0` selects one KV stream per sequence. It is the only mode that is correct for this model
(see [CORRECTNESS.md](CORRECTNESS.md)); the context size is then split evenly: every agent can hold
`n_ctx / n_seq_max` tokens.
