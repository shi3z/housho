cmake_minimum_required(VERSION 3.20)
project(housho LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Inference backend: a built llama.cpp tree (the qwen4exp branch for Qwen3.8 Flash Next). See docs/BUILD.md.
set(LLAMA_DIR "$ENV{HOME}/llama.cpp" CACHE PATH "llama.cpp source tree with build/bin")
set(LLAMA_LIB_DIR "${LLAMA_DIR}/build/bin" CACHE PATH "directory with libllama.so and libggml*.so")
# The old backend and the tools that compare against it are optional: the native engine, the runtime built on it
# (housho_rt_native) and their tests need no llama.cpp. Default: ON when the library is there.
if(EXISTS "${LLAMA_LIB_DIR}/libllama.so")
  option(HOUSHO_REFERENCE_BACKEND "Build the llama.cpp-based backend and the comparison tools" ON)
else()
  option(HOUSHO_REFERENCE_BACKEND "Build the llama.cpp-based backend and the comparison tools" OFF)
endif()
if(HOUSHO_REFERENCE_BACKEND AND NOT EXISTS "${LLAMA_LIB_DIR}/libllama.so")
  message(FATAL_ERROR "libllama.so not found in ${LLAMA_LIB_DIR}; set -DLLAMA_DIR or -DLLAMA_LIB_DIR, or -DHOUSHO_REFERENCE_BACKEND=OFF")
endif()
message(STATUS "HOUSHO reference backend (llama.cpp): ${HOUSHO_REFERENCE_BACKEND}")

find_path(NVML_INCLUDE nvml.h HINTS /usr/local/cuda/include ENV CUDA_HOME PATH_SUFFIXES include REQUIRED)
find_library(NVML_LIB nvidia-ml REQUIRED)

if(HOUSHO_REFERENCE_BACKEND)
add_library(housho STATIC
  src/inference/engine.cpp
  src/scheduler/scheduler.cpp
  src/telemetry/telemetry.cpp
  src/memory/memory.cpp
  src/memory/experience.cpp
  src/agent/agent.cpp
  src/agent/chat_format.cpp
)
target_include_directories(housho PUBLIC include
  PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/vendor ${NVML_INCLUDE})
target_link_directories(housho PUBLIC ${LLAMA_LIB_DIR})
target_link_libraries(housho PUBLIC llama ggml ggml-base ${NVML_LIB} pthread)
target_compile_options(housho PRIVATE -Wall -Wextra)
set(CMAKE_BUILD_RPATH ${LLAMA_LIB_DIR})

add_executable(test_correctness tests/test_correctness.cpp)
target_link_libraries(test_correctness housho)

add_executable(bench_scaling benchmarks/bench_scaling.cpp)
target_link_libraries(bench_scaling housho)

add_executable(probe_noise tests/probe_noise.cpp)
target_link_libraries(probe_noise housho)

add_executable(test_memory tests/test_memory.cpp)
target_link_libraries(test_memory housho)

add_executable(test_agent tests/test_agent.cpp)
target_link_libraries(test_agent housho)

add_executable(housho-agent examples/agent_cli.cpp)
target_link_libraries(housho-agent housho)

add_executable(bench_swe benchmarks/bench_swe.cpp)
target_link_libraries(bench_swe housho)

add_executable(probe_copy tests/probe_copy.cpp)
target_link_libraries(probe_copy housho)

add_executable(correctness_matrix tests/correctness_matrix.cpp)
target_link_libraries(correctness_matrix housho)

add_executable(bench_vram benchmarks/bench_vram.cpp)
target_link_libraries(bench_vram housho)
target_include_directories(bench_vram PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR}/ggml/include)

add_executable(bench_projects benchmarks/bench_projects.cpp)
target_link_libraries(bench_projects housho)

add_executable(bench_dag benchmarks/bench_dag.cpp)
target_link_libraries(bench_dag housho)
target_include_directories(bench_dag PRIVATE ${LLAMA_DIR}/vendor)

# Shared physical KV pool against uncached runs; links the backend only, runs on the CPU.
add_executable(test_paged_kv tests/test_paged_kv.cpp)
target_include_directories(test_paged_kv PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
target_link_directories(test_paged_kv PRIVATE ${LLAMA_LIB_DIR})
target_link_libraries(test_paged_kv llama ggml ggml-base pthread)

# First operation at which a batched run departs from a solo run; links the backend only.
add_executable(trace_divergence tests/trace_divergence.cpp)
target_include_directories(trace_divergence PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
target_link_directories(trace_divergence PRIVATE ${LLAMA_LIB_DIR})
target_link_libraries(trace_divergence llama ggml ggml-base pthread)
endif() # HOUSHO_REFERENCE_BACKEND

# ---- Native engine (no llama.cpp / ggml in this library) ----
# no model and no GPU needed
add_executable(test_experience tests/test_experience.cpp src/memory/experience.cpp)
target_include_directories(test_experience PRIVATE include third_party)

add_library(housho_native STATIC
  src/native/gguf.cpp
  src/native/context.cpp
  src/native/layout.cpp
  src/native/qwen38_ref.cpp
  src/native/tokenizer.cpp
  src/native/muse_config.cpp
  src/native/muse_ref.cpp
)
# The Muse CPU reference sums in float64 with vector code (AVX2, FMA) and rounds K/V rows with F16C; this file only.
set_source_files_properties(src/native/muse_ref.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
target_include_directories(housho_native PUBLIC include)
target_compile_options(housho_native PRIVATE -Wall -Wextra -O2)
find_package(OpenMP REQUIRED)
target_link_libraries(housho_native PUBLIC OpenMP::OpenMP_CXX)

if(HOUSHO_REFERENCE_BACKEND)
# Native scalar reference against the reference backend (the backend is linked by the test only).
add_executable(native_ref_check tests/native_ref_check.cpp)
target_include_directories(native_ref_check PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
target_link_directories(native_ref_check PRIVATE ${LLAMA_LIB_DIR})
target_link_libraries(native_ref_check housho_native llama ggml ggml-base pthread)
endif()

add_executable(native_gguf_dump tests/native_gguf_dump.cpp)
target_link_libraries(native_gguf_dump housho_native)

# Precision sensitivity of single operations: native code only.
add_executable(native_precision tests/native_precision.cpp)
target_link_libraries(native_precision housho_native)

add_executable(native_moe_dump tests/native_moe_dump.cpp)
target_link_libraries(native_moe_dump housho_native)

if(HOUSHO_REFERENCE_BACKEND)
# The reference tokenizer, for scripts/check_tokenizer.sh only.
add_executable(ref_tokenize tests/ref_tokenize.cpp)
target_include_directories(ref_tokenize PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
target_link_directories(ref_tokenize PRIVATE ${LLAMA_LIB_DIR})
target_link_libraries(ref_tokenize llama ggml ggml-base pthread)
endif()

add_executable(native_ple_rows tests/native_ple_rows.cpp)
target_link_libraries(native_ple_rows housho_native)
add_executable(native_tokenize tests/native_tokenize.cpp)
target_link_libraries(native_tokenize housho_native)
add_executable(native_chat_template_test tests/native_chat_template_test.cpp)
target_link_libraries(native_chat_template_test housho_native)

add_executable(native_fork_test tests/native_fork_test.cpp)
target_link_libraries(native_fork_test housho_native)

add_executable(native_layout_test tests/native_layout_test.cpp)
target_link_libraries(native_layout_test housho_native)

# Muse Glimmer (GGUF architecture muse-glimmer): Q4_K decoder, configuration and tensor inventory. CPU only.
add_executable(native_q4k_test tests/native_q4k_test.cpp)
target_include_directories(native_q4k_test PRIVATE include)
add_executable(muse_config_check tests/muse_config_check.cpp)
target_link_libraries(muse_config_check housho_native)
add_executable(muse_q4k_blocks tests/muse_q4k_blocks.cpp)
target_link_libraries(muse_q4k_blocks housho_native)
# CPU reference of the forward pass against the study's float32 reference dumps.
add_executable(muse_ref_check tests/muse_ref_check.cpp)
target_link_libraries(muse_ref_check housho_native)

# ---- Scripted engine (housho/engine_mock.h): the scheduler and the agent runtime on the CPU, with the model's own
# tokenizer and scripted replies. Tests only.
add_library(housho_rt_mock STATIC
  src/inference/engine_mock.cpp
  src/scheduler/scheduler.cpp
  src/telemetry/telemetry.cpp
  src/memory/memory.cpp
  src/memory/experience.cpp
  src/agent/agent.cpp
  src/agent/chat_format.cpp
)
target_include_directories(housho_rt_mock PUBLIC include PRIVATE third_party ${NVML_INCLUDE})
target_link_libraries(housho_rt_mock PUBLIC housho_native ${NVML_LIB} pthread)
# The server on the scripted engine: its HTTP paths (chat completions, streaming, sessions, fork, cancel) on the CPU.
# Replies come from HOUSHO_MOCK_REPLIES (engine_mock.cpp). Tests only (scripts/serve_mock_test.sh).
add_executable(housho-serve-mock src/server/serve.cpp third_party/cpp-httplib/httplib.cpp)
target_include_directories(housho-serve-mock PRIVATE third_party third_party/cpp-httplib)
target_link_libraries(housho-serve-mock housho_rt_mock)
# Chat formats: rendering against the model's own template run by jinja2 (cases from scripts/gen_chat_format_cases.py),
# the stream parser, argument typing. Needs the model file for its tokenizer only.
add_executable(chat_format_test tests/chat_format_test.cpp)
target_include_directories(chat_format_test PRIVATE third_party)
target_link_libraries(chat_format_test housho_rt_mock)
# The host side of sampling on synthetic logits: top-k, temperature, nucleus, seeds, candidate pool against whole row.
add_executable(sampler_test tests/sampler_test.cpp)
target_link_libraries(sampler_test housho_rt_mock)
# The prompts the agent runtime builds, byte for byte, against a golden record (see the file's head).
add_executable(agent_prompt_golden tests/agent_prompt_golden.cpp)
target_link_libraries(agent_prompt_golden housho_rt_mock)
# Output by reference (AgentConfig::output_ref, default off): stub, out_read / out_grep, refusals, on the scripted engine.
add_executable(output_ref_test tests/output_ref_test.cpp)
target_link_libraries(output_ref_test housho_rt_mock)
# Row selection of the scheduler (HOUSHO_DECODE_BATCH, HOUSHO_STEP_BUDGET_MS, HOUSHO_SCHED_AGING) on the scripted engine:
# the same output under every policy, the waiting bound, no starvation. CPU only; the model file for its tokenizer.
# trace replay on the scripted engine (CPU): scheduler logic only, for switches whose effect is on admission and rows
add_executable(trace_replay_mock tests/trace_replay.cpp)
target_include_directories(trace_replay_mock PRIVATE third_party)
target_link_libraries(trace_replay_mock housho_rt_mock)
add_executable(sched_resume_check_mock tests/sched_resume_check.cpp)
target_link_libraries(sched_resume_check_mock housho_rt_mock)
add_executable(prefix_wait_test_mock tests/prefix_wait_test.cpp)
target_compile_definitions(prefix_wait_test_mock PRIVATE HOUSHO_PWT_MOCK=1)
target_link_libraries(prefix_wait_test_mock housho_rt_mock)
add_executable(coop_bench_mock benchmarks/coop/coop_bench.cpp)
target_compile_definitions(coop_bench_mock PRIVATE HOUSHO_COOP_MOCK=1)
target_include_directories(coop_bench_mock PRIVATE third_party)
target_link_libraries(coop_bench_mock housho_rt_mock)
# ---- Parallel Web Research (docs/parallel-research.md): web client, evidence store and tools on the agent runtime.
# A library of its own: nothing else links libcurl, and the runtime libraries do not depend on it.
find_package(CURL QUIET)
find_package(OpenSSL QUIET)
if(CURL_FOUND AND OpenSSL_FOUND)
  set(HOUSHO_RESEARCH ON)
  add_library(housho_research STATIC src/agent/research.cpp)
  target_include_directories(housho_research PUBLIC include PRIVATE third_party)
  target_compile_options(housho_research PRIVATE -Wall -Wextra)
  target_link_libraries(housho_research PUBLIC housho_native CURL::libcurl OpenSSL::Crypto pthread)
  # the web layer and the research mode of the runtime on the scripted engine (scripts/research_mock_test.sh)
  add_executable(research_test tests/research_test.cpp)
  target_include_directories(research_test PRIVATE third_party)
  target_link_libraries(research_test housho_research housho_rt_mock)
  add_executable(research_bench_mock benchmarks/research/research_bench.cpp)
  target_compile_definitions(research_bench_mock PRIVATE HOUSHO_RESEARCH_MOCK=1)
  target_include_directories(research_bench_mock PRIVATE third_party)
  target_link_libraries(research_bench_mock housho_research housho_rt_mock)
  # "Parallel Research" mode of the server (GET /research, /v1/research): only in builds that have libcurl
  target_compile_definitions(housho-serve-mock PRIVATE HOUSHO_RESEARCH=1)
  target_link_libraries(housho-serve-mock housho_research)
else()
  message(STATUS "Parallel Web Research: libcurl or OpenSSL not found, targets skipped")
endif()
add_executable(agent_tier_test tests/agent_tier_test.cpp)
target_link_libraries(agent_tier_test housho_rt_mock)
add_executable(sched_policy_test tests/sched_policy_test.cpp)
target_link_libraries(sched_policy_test housho_rt_mock)

# ---- Native CUDA (A100 / SM80). No llama.cpp or ggml. ----
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(native_cuda_n4_bench src/native/cuda/n4_bench.cu)
  set_target_properties(native_cuda_n4_bench PROPERTIES CUDA_ARCHITECTURES 80 CUDA_STANDARD 17)
  target_compile_options(native_cuda_n4_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_link_libraries(native_cuda_n4_bench housho_native CUDA::cublas CUDA::cudart)
  add_executable(native_cuda_n4_grouped_bench src/native/cuda/n4_grouped_bench.cu)
  set_target_properties(native_cuda_n4_grouped_bench PROPERTIES CUDA_ARCHITECTURES 80 CUDA_STANDARD 17)
  target_link_libraries(native_cuda_n4_grouped_bench housho_native CUDA::cudart)
  # The GPU engine proper: native code, CUDA runtime only.
  add_library(housho_native_cuda STATIC src/native/cuda/moe.cu src/native/cuda/dense.cu src/native/cuda/layer.cu src/native/cuda/kv.cu src/native/cuda/model.cu src/native/cuda/agents.cpp
    src/native/cuda/gpu_model.cpp src/native/cuda/q4k.cu src/native/cuda/q4k_tc.cu src/native/cuda/muse_model.cu src/native/cuda/muse_layer.cu src/native/cuda/muse_attn.cu)
  set_target_properties(housho_native_cuda PROPERTIES CUDA_ARCHITECTURES 80 CUDA_STANDARD 17)
  target_compile_options(housho_native_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_link_libraries(housho_native_cuda PUBLIC housho_native CUDA::cudart)
  add_executable(native_cuda_moe_check tests/native_cuda_moe_check.cpp)
  target_link_libraries(native_cuda_moe_check housho_native_cuda)
  add_executable(native_cuda_layer_check tests/native_cuda_layer_check.cpp)
  target_link_libraries(native_cuda_layer_check housho_native_cuda)
  add_executable(native_cuda_model_check tests/native_cuda_model_check.cpp)
  target_link_libraries(native_cuda_model_check housho_native_cuda)
  # The agent runtime on the native engine: same scheduler, memory and agent sources as the
  # old backend's library, with the native implementation of housho::Engine. Links no
  # llama.cpp or GGML code (the JSON header is the vendored third_party copy).
  add_library(housho_rt_native STATIC
    src/inference/engine_native.cpp
    src/scheduler/scheduler.cpp
    src/telemetry/telemetry.cpp
    src/memory/memory.cpp
    src/memory/experience.cpp
    src/agent/agent.cpp
  src/agent/chat_format.cpp
  )
  target_include_directories(housho_rt_native PUBLIC include PRIVATE third_party ${NVML_INCLUDE})
  target_link_libraries(housho_rt_native PUBLIC housho_native_cuda ${NVML_LIB} pthread)
  add_executable(bench_swe_native benchmarks/bench_swe.cpp)
  target_include_directories(bench_swe_native PRIVATE third_party)
  target_link_libraries(bench_swe_native housho_rt_native)
  add_executable(housho-agent-native examples/agent_cli.cpp)
  target_link_libraries(housho-agent-native housho_rt_native)
  # Session server for evaluation harnesses. cpp-httplib (MIT, third_party) is the only addition; no inference code.
  add_executable(test_kv_pressure tests/test_kv_pressure.cpp)
  target_link_libraries(test_kv_pressure housho_rt_native)
  add_executable(vcm_disk_check tests/vcm_disk_check.cpp)
  target_link_libraries(vcm_disk_check housho_rt_native)
  add_executable(vcm3_state_swap tests/vcm3_state_swap.cu)
  target_link_libraries(vcm3_state_swap housho_native_cuda)
  add_executable(bench_vcm_matrix tests/bench_vcm_matrix.cpp)
  target_link_libraries(bench_vcm_matrix housho_rt_native)
  add_executable(vcm3_engine_check tests/vcm3_engine_check.cpp)
  target_link_libraries(vcm3_engine_check housho_rt_native)
  # Sequence ids exhausted while a copy is pending and a snapshot is parked: create() must not hang the scheduler.
  add_executable(sched_seq_exhaust tests/sched_seq_exhaust.cpp)
  target_link_libraries(sched_seq_exhaust housho_rt_native)
  add_executable(bench_sched_mix tests/bench_sched_mix.cpp)
  target_link_libraries(bench_sched_mix housho_rt_native)
  target_include_directories(bench_sched_mix PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  # Replays the shape of saved agent sessions (scripts/extract_trace.py) on the scheduler: no Docker, no tools.
  add_executable(coop_bench benchmarks/coop/coop_bench.cpp)
  target_include_directories(coop_bench PRIVATE third_party)
  target_link_libraries(coop_bench housho_rt_native)
  add_executable(prefix_wait_test tests/prefix_wait_test.cpp)
  target_link_libraries(prefix_wait_test housho_rt_native)
  if(HOUSHO_RESEARCH)
    add_executable(research_bench benchmarks/research/research_bench.cpp)
    target_include_directories(research_bench PRIVATE third_party)
    target_link_libraries(research_bench housho_research housho_rt_native)
  endif()
  add_executable(sched_resume_check tests/sched_resume_check.cpp)
  target_link_libraries(sched_resume_check housho_rt_native)
  add_executable(trace_replay tests/trace_replay.cpp)
  target_include_directories(trace_replay PRIVATE third_party)
  target_link_libraries(trace_replay housho_rt_native)
  add_executable(housho-serve src/server/serve.cpp third_party/cpp-httplib/httplib.cpp)
  target_include_directories(housho-serve PRIVATE third_party third_party/cpp-httplib)
  target_link_libraries(housho-serve housho_rt_native)
  if(TARGET housho_research)
    target_compile_definitions(housho-serve PRIVATE HOUSHO_RESEARCH=1)
    target_link_libraries(housho-serve housho_research)
  endif()
  add_executable(test_agent_native tests/test_agent.cpp)
  target_link_libraries(test_agent_native housho_rt_native)
  foreach(b bench_scaling bench_projects bench_dag)
    add_executable(${b}_native benchmarks/${b}.cpp)
    target_include_directories(${b}_native PRIVATE third_party)
    target_link_libraries(${b}_native housho_rt_native)
  endforeach()
  foreach(t test_correctness test_memory correctness_matrix)
    add_executable(${t}_native tests/${t}.cpp)
    target_include_directories(${t}_native PRIVATE third_party)
    target_link_libraries(${t}_native housho_rt_native)
  endforeach()
  add_executable(vcm3_share_check tests/vcm3_share_check.cpp)
  target_link_libraries(vcm3_share_check housho_native_cuda)
  add_executable(native_kv_stress tests/native_kv_stress.cpp)
  target_link_libraries(native_kv_stress housho_native_cuda)
  add_executable(native_kv_partial_restore tests/native_kv_partial_restore.cpp)
  target_link_libraries(native_kv_partial_restore housho_native_cuda)
  add_executable(native_kv_tier_check tests/native_kv_tier_check.cpp)
  target_link_libraries(native_kv_tier_check housho_native_cuda)
  add_executable(native_gdn_chunk_check tests/native_gdn_chunk_check.cpp)
  target_link_libraries(native_gdn_chunk_check housho_native_cuda)
  add_executable(native_cuda_profile tests/native_cuda_profile.cpp)
  target_link_libraries(native_cuda_profile housho_native_cuda)
  add_executable(native_sampling_check tests/native_sampling_check.cpp)
  target_link_libraries(native_sampling_check housho_rt_native)
  add_executable(native_cuda_quality_probe tests/native_cuda_quality_probe.cpp)
  target_link_libraries(native_cuda_quality_probe housho_native_cuda)
  add_executable(native_cuda_agent_bench tests/native_cuda_agent_bench.cpp)
  target_link_libraries(native_cuda_agent_bench housho_native_cuda)
  add_executable(native_cuda_state_study tests/native_cuda_state_study.cpp)
  target_compile_options(native_cuda_state_study PRIVATE -fopenmp)
  target_link_libraries(native_cuda_state_study housho_native_cuda)
  add_executable(native_cuda_dense_check tests/native_cuda_dense_check.cpp)
  target_compile_options(native_cuda_dense_check PRIVATE -fopenmp)
  target_link_libraries(native_cuda_dense_check housho_native_cuda)
  add_executable(native_cuda_kernel_bench tests/native_cuda_kernel_bench.cu)
  target_link_libraries(native_cuda_kernel_bench housho_native_cuda)
  # Selection of the model class by general.architecture; makes no CUDA call.
  add_executable(muse_backend_select tests/muse_backend_select.cpp)
  target_link_libraries(muse_backend_select housho_native_cuda)
  # Q4_K kernels against the CPU decoder on real tensors of the Muse file.
  # MuseGpu against the references, chunking / batch invariance, generation, fork, first speed numbers (GPU: slot scripts)
  add_executable(muse_cuda_check tests/muse_cuda_check.cpp)
  target_link_libraries(muse_cuda_check housho_native_cuda)
  add_executable(muse_diag_dump tests/muse_diag_dump.cpp)
  target_link_libraries(muse_diag_dump housho_native_cuda)
  # synthetic whole-model speed grid (sequences x context, prefill chunks, sustained decode)
  add_executable(muse_grid tests/muse_grid.cpp)
  target_link_libraries(muse_grid housho_native_cuda)
  # Separate page lifetimes of full and sliding layers (HOUSHO_MUSE_KV_RING) against clean executions (GPU: slot scripts)
  add_executable(muse_kv_ring_check tests/muse_kv_ring_check.cpp)
  target_compile_options(muse_kv_ring_check PRIVATE -fopenmp)
  target_link_libraries(muse_kv_ring_check housho_native_cuda)
  add_executable(muse_q4k_check tests/muse_q4k_check.cu)
  set_target_properties(muse_q4k_check PROPERTIES CUDA_ARCHITECTURES 80 CUDA_STANDARD 17)
  target_compile_options(muse_q4k_check PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_link_libraries(muse_q4k_check housho_native_cuda)
  # Linear-layer kernel families (scalar, Tensor Core) against a cuBLAS yardstick; cuBLAS is linked by this benchmark only.
  add_executable(muse_gemm_bench tests/muse_gemm_bench.cu)
  set_target_properties(muse_gemm_bench PROPERTIES CUDA_ARCHITECTURES 80 CUDA_STANDARD 17)
  target_compile_options(muse_gemm_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_link_libraries(muse_gemm_bench housho_native_cuda CUDA::cublas)
  # Attention kernels (ref, fast) on synthetic K/V pages of the model's shapes: time per row and layer, bit identity.
  add_executable(muse_attn_bench tests/muse_attn_bench.cu)
  set_target_properties(muse_attn_bench PROPERTIES CUDA_ARCHITECTURES 80 CUDA_STANDARD 17)
  target_link_libraries(muse_attn_bench housho_native_cuda)
endif()
