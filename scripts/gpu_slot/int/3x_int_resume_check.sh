#!/bin/bash
# muse-int: cancel / stop / pause and resume through the scheduler against an uninterrupted greedy generation
# (tests/sched_resume_check.cpp): prompt 1,900 + 400 generated tokens (crosses position 2,048), 6 background contexts
# decoding all the time. Ring off, then ring on with the page-table check and poisoned freed pages. About 5 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/sched_resume_check.v6
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=8
for ring in 0 1; do
  echo "=== ring $ring"
  HOUSHO_MUSE_KV_RING=$ring HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 400 $BIN $M --prompt 1900 --gen 400 --bg 6 2>&1 | grep -E "reference|PASS|FAIL|SCHED_RESUME|error|what\(\)|muse kv check" | cut -c1-400
  echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
done
echo "end $(date -Is) gpu $($Q)"
