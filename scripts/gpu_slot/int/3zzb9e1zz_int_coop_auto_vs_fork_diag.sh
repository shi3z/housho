#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): diagnosis. Repetition 1 at 8K x 32 (private 128): auto 67.0 s,
# fork 42.8 s wall on identical rows and tokens, both from 68 C at full clock; GPU utilisation 26-60 % in the decode
# phase of the auto arm against 96-98 % in the fork arm. This run prints the scheduler's time accounts of both arms
# (driver v22 = v20 + the TIMING line). Each arm its own process from <= 68 C. Up to 20 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/coop_bench.v22
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_DUP_CENSUS=1
for arm in auto fork; do
  for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"
  mkdir -p $S/int/diag_af
  HOUSHO_PREFIX_WAIT=$([ $arm = auto ] && echo 1 || echo 0) timeout 400 $BIN $M --material $W/benchmarks/coop/data/material.txt --assignments $W/benchmarks/coop/data/assignments.json --out-dir $S/int/diag_af \
    --cells $arm:8192:32:128 2>&1 | grep -E "COOP|rror|what\(\)" | cut -c1-3000
  echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
done
echo "end $(date -Is) gpu $($Q)"
