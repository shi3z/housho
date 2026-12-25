#!/bin/bash
# muse-int: one context with a 32K prefix, HOUSHO_PREFIX_WAIT off against on, each arm in a process of its own, each
# started at <= 68 C, in both orders (off, on, on, off). Question: grid c showed 50.8 s with the switch on against
# 40.3 s off for identical rows (the off run came first after cooling) - wait path or clock/thermal state?
# Temperature and clock are sampled every 5 s DURING each run. About 14 minutes with cooling.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v17
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48
arm() { # off|on
  cool
  echo "=== arm $1"
  ( while true; do echo "  during: $(nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null || $Q)"; sleep 5; done ) &
  local TP=$!
  if [ "$1" = off ]; then X="--sweep-off-only"; else X="--sweep-base-max 0"; fi
  timeout 400 $BIN $M --only-sweep --prefix 32768 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 33024 --sweep 1 $X --deadline 300 2>&1 | grep -E "SWEEP_ARM|FAIL|rror|what\(\)" | cut -c1-300
  echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
  kill $TP 2>/dev/null; wait $TP 2>/dev/null
}
arm off; arm on; arm on; arm off
echo "end $(date -Is) gpu $($Q)"
