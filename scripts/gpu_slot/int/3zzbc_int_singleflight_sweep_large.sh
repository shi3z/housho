#!/bin/bash
# muse-int: single-flight prefix prefill, 256, 512 and 1,024 simultaneous submissions (tests/prefix_wait_test.cpp).
# Prefix 2,415 tokens shared, suffix 64..68, 16 generated: a context owns at most 3 pages (10.2 MB) beside the shared
# prefix, so 1,024 contexts need about 10.5 GB of KV (arithmetic). Without sharing 1,024 x 2,495 positions would be
# 136 GB, which does not fit: the base above 128 is arithmetic (submitted tokens), not a run.
# One process per size, so that a failure at one size does not hide the others. About 12 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v17
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=24
( while true; do sleep 30; echo "  during: $($Q)"; done ) &
TP=$!; trap "kill $TP 2>/dev/null" EXIT
for n in 256 512 1024; do
  cool
  echo "=== n $n"
  timeout 420 $BIN $M --only-sweep --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --sweep $n --sweep-base-max 0 2>&1 | grep -E "SWEEP|FAIL|ok|PREFIX|error|what\(\)|rror" | cut -c1-500
  echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
done
echo "end $(date -Is) gpu $($Q)"
