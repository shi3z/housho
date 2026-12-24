#!/bin/bash
# Reproduces the pure-decode measurement of the configuration saved on 2026-12-23 (docs/speed-config-20261223.md):
# default engine, all kernel switches, all switches + replay of a captured step, at one batch size.
#   scripts/repro_decode_switches.sh <model.gguf> [build dir = build-switches-1223] [out dir] [batch = 32]
# Every switch stays separate; this script only sets them together. The logits hash must be equal in the three runs.
set -u
MODEL=$1; BIN=${2:-build-switches-1223}; OUT=${3:-results/native_cuda/repro_decode_$(date +%Y%m%d_%H%M%S)}; B=${4:-32}
SW="HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1"
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
sha256sum "$BIN/native_cuda_profile" > "$OUT/binary.txt"; git rev-parse HEAD >> "$OUT/binary.txt" 2>/dev/null
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() {
    local name=$1 envs=$2; shift 2
    local n=0; while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 48 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi -i 0 --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    env $envs timeout 1500 "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context 8192 --steps 60 --batch $B "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    echo $? > "$OUT/$name.exit"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    local ms=$(grep SPLIT $OUT/$name.txt | sed 's/.*ms_per_step \([0-9.]*\).*/\1/') hash=$(grep SPLIT $OUT/$name.txt | sed 's/.*hash \([0-9a-f]*\).*/\1/')
    echo "$name exit $(cat $OUT/$name.exit) ms_per_step $ms tok_s $(python3 -c "print('%.1f' % ($B*1000/$ms))" 2>/dev/null) hash $hash clock_min $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' $OUT/$name.gpu.csv) temp_max $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' $OUT/$name.gpu.csv)" | tee -a "$OUT/summary.txt"
}
run default X=0
run all "$SW"
run all_graph "HOUSHO_STREAM=1 HOUSHO_IDX_BUCKET=64 $SW" --graph 1
[ "$(grep -o 'hash [0-9a-f]*' $OUT/summary.txt | sort -u | wc -l)" = 1 ] && echo "HASH EQUAL" | tee -a "$OUT/summary.txt" || echo "HASH DIFFERS" | tee -a "$OUT/summary.txt"
