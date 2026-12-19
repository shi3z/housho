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
if(NOT EXISTS "${LLAMA_LIB_DIR}/libllama.so")
  message(FATAL_ERROR "libllama.so not found in ${LLAMA_LIB_DIR}; set -DLLAMA_DIR or -DLLAMA_LIB_DIR")
endif()

find_path(NVML_INCLUDE nvml.h HINTS /usr/local/cuda/include ENV CUDA_HOME PATH_SUFFIXES include REQUIRED)
find_library(NVML_LIB nvidia-ml REQUIRED)

add_library(housho STATIC
  src/inference/engine.cpp
  src/scheduler/scheduler.cpp
  src/telemetry/telemetry.cpp
  src/memory/memory.cpp
  src/agent/agent.cpp
)
target_include_directories(housho PUBLIC include
  PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR}/ggml/include ${NVML_INCLUDE})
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
