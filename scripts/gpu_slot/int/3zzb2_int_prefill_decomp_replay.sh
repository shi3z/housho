#!/bin/bash
# muse-int: prefill decomposition THROUGH THE REAL SCHEDULER: trace replay (tests/trace_replay.cpp) of load_default_p8
# (8 sessions of real agents) with HOUSHO_MUSE_STEP_STATS=1 (host launch time and GPU wait per kind of step, rows and
# position), HOUSHO_STEP_LOG, and the component events (HOUSHO_MUSE_PROFILE=1: attention, products, norms, K/V write,
# head). Two runs of the same replay: one from <= 68 C limited to 150 s (mostly cool), one directly after it for 420 s
# (hot: sustained-load numbers). Temperature and clock sampled every 5 s. About 12 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/trace_replay.v9
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
TR=$W/tests/data/traces/load_default_p8.trace.json
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
O=$S/int/decomp; mkdir -p $O
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
for i in $(seq 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=40 HOUSHO_MUSE_STEP_STATS=1 HOUSHO_MUSE_PROFILE=1
for run in cool:150 hot:420; do
  name=${run%%:*}; lim=${run##*:}
  echo "=== $name (time limit $lim s): before $($Q)"
  ( while :; do echo "$(date +%s) $($Q)"; sleep 5; done > $O/$name.smi 2>/dev/null ) & smp=$!
  HOUSHO_STEP_LOG=$O/$name.steps.txt timeout $((lim + 240)) $BIN $M $TR --replicate 1 --agents 8 --ctx-per-seq 32768 --time-limit $lim --out $O/$name.json --label decomp_$name > $O/$name.txt 2> $O/$name.err
  echo "exit $? after $($Q)"
  kill $smp 2>/dev/null; wait $smp 2>/dev/null
  grep -E "^RESULT" $O/$name.txt | cut -c1-600
  echo "errors: $(grep -c ERROR $O/$name.txt)"
  grep "^MUSE_STEP_STATS" $O/$name.err | sed "s/^MUSE_STEP_STATS /STATS $name /"
  awk -F'[ ,]+' '{t+=$2; c+=$3; n++; if ($3<m||m=="") m=$3} END {printf "gpu during run: mean %.1f C, mean clock %.0f MHz, min clock %d MHz (%d samples)\n", t/n, c/n, m, n}' $O/$name.smi
done
echo "end $(date -Is) gpu $($Q)"
