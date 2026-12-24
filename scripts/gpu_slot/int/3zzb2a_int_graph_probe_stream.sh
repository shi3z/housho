#!/bin/bash
# Second pass of the graph probe: 3zzb1 could not capture because the Muse engine launches on the default stream;
# HOUSHO_STREAM=1 (existing switch) gives it an explicit stream. Direct pass on that stream, then the capture pass.
# muse-int: would a CUDA graph of the Muse step pay? Measurement only (tests/muse_grid.cpp, HOUSHO_MUSE_STEP_STATS).
# Cells: decode at 1, 8, 32, 128 rows (forks of a 2,048 and of an 8,192 context), prefill chunks of 1,024 rows at
# positions 0 and 8,192. Three passes over the same cells, each from <= 68 C (cold, short):
#   direct   HOUSHO_MUSE_STEP_STATS=1, no stream events: host time of the launches (enqueue) and the wait for the GPU
#   events   the same with the component events (the tool's default): sum of the kernel times on the GPU
#   graph    HOUSHO_MUSE_STEP_STATS=2: each step captured as a CUDA graph (kernel / memcpy nodes counted), instantiated
#            and launched once; launch_to_done_ms is the step with every kernel enqueued in one call - the most a
#            reusable graph could reach (instantiation, which a reusable graph pays once per shape, is listed apart)
# About 8 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/muse_grid.v9
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
O=$S/int/graph; mkdir -p $O
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
run() { # name, env...
  local name=$1; shift
  cool
  echo "=== $name: decode"
  env "$@" timeout 300 $BIN $M $IDS --mode decode --kind forks --ctx 2048,8192 --seqs 1,8,32,128 --steps 30 --kv-gib 6 > $O/$name.decode.log 2>&1; echo "exit $? gpu $($Q)"
  cool
  echo "=== $name: prefill"
  env "$@" timeout 300 $BIN $M $IDS --mode prefill --chunks 1024 --at 0,8192 --kv-gib 6 > $O/$name.prefill.log 2>&1; echo "exit $? gpu $($Q)"
  grep -hE "error|what\(\)|terminate" $O/$name.decode.log $O/$name.prefill.log | head -5
  grep -h "^MUSE_STEP_STATS" $O/$name.decode.log $O/$name.prefill.log | sed "s/^MUSE_STEP_STATS /STATS $name /"
}
run direct_stream HOUSHO_STREAM=1 HOUSHO_MUSE_STEP_STATS=1 HOUSHO_MUSE_PROFILE=0
run graph_stream HOUSHO_STREAM=1 HOUSHO_MUSE_STEP_STATS=2 HOUSHO_MUSE_PROFILE=0
grep -hE "tok/s|rows/s" $O/direct_stream.decode.log $O/direct_stream.prefill.log | cut -c1-200 | head -20
echo "end $(date -Is) gpu $($Q)"
