#!/bin/bash
# muse-int: window pool fit estimate (HOUSHO_MUSE_KV_FIT_CAP, default off). Found in 3zzb9d: 8 fresh 33K prompts,
# 2 admitted, the other 6 ended with "KV cache is full" although 48 GiB were nearly empty: the job-sized fit check
# counted every prompt position as a local page. (a) reproduce with the switch off, (b) the same cell with it on,
# (c) identity + strict page-table check: 16K x 8 greedy with HOUSHO_MUSE_KV_CHECK=1, switch off and on, reply hashes.
# Stated: up to 30 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/coop_bench.v21
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_PREFIX_WAIT=0
run() { # label, cap, check, cells, extra
  for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "$1: cooled: $($Q)"
  mkdir -p $S/int/fitcap/$1
  HOUSHO_MUSE_KV_FIT_CAP=$2 HOUSHO_MUSE_KV_CHECK=$3 timeout 600 $BIN $M --material $W/benchmarks/coop/data/material.txt --assignments $W/benchmarks/coop/data/assignments.json --out-dir $S/int/fitcap/$1 \
    --cells $4 $5 2>&1 | grep -E "COOP|rror|what\(\)|check|refus" | cut -c1-900
  echo "$1: exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
}
run a_off_32k 0 0 independent:32768:8:128
run b_on_32k 1 0 independent:32768:8:128
run c_off_16k_greedy 0 1 independent:16384:8:128 --greedy
run c_on_16k_greedy 1 1 independent:16384:8:128 --greedy
echo "end $(date -Is) gpu $($Q)"
