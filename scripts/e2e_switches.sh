#!/bin/bash
# End-to-end effect of the kernel switches, alone and together (effects are not added up: the combination is measured).
#   scripts/e2e_switches.sh <model.gguf> <build dir> <out dir>
# Steady decode steps of the whole model per batch size: default, HOUSHO_Q8_NB=auto, HOUSHO_GDN_DIRECT=4, both, default again.
# The logits hash must be equal in all five. Each run starts at 70 C or below and has its 1 Hz temperature / clock / power log.
set -u
MODEL=$1; BIN=$2; OUT=$3; BATCHES=${BATCHES:-"1 4 8 16 24 32"}; CTX=${CTX:-8192}; STEPS=${STEPS:-60}
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() {
    local name=$1 envs=$2; shift 2
    [ -e "$OUT/$name.exit" ] && return
    local n=0; while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 48 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    env $envs timeout 1500 "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    echo $? > "$OUT/$name.exit"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$name exit $(cat $OUT/$name.exit) temp_max $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' $OUT/$name.gpu.csv) clock_min $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' $OUT/$name.gpu.csv) | $(grep SPLIT $OUT/$name.txt | sed 's/host_enqueue.*logits_hash/hash/')"
}
for B in $BATCHES; do
    run b${B}_default X=0 --batch $B
    run b${B}_q8 HOUSHO_Q8_NB=auto --batch $B
    run b${B}_gdn HOUSHO_GDN_DIRECT=4 --batch $B
    run b${B}_both "HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4" --batch $B
    run b${B}_default2 X=0 --batch $B
done
echo E2E_SWITCHES_DONE
