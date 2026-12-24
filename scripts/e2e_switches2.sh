#!/bin/bash
# End-to-end effect of the MoE router chain switches, alone, together and with the earlier two (the combination is
# measured, not added up).   scripts/e2e_switches2.sh <model.gguf> <build dir> <out dir>
#   router  HOUSHO_ROUTER_NT=auto        router sums with as many token slots per block as the step has (T <= 4)
#   scan    HOUSHO_MOE_GROUP_SCAN=1      grouping: offsets by a parallel scan
#   moe     both
#   prev    HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4   (measured 2026-12-23, e2e_switches_run1)
#   all     the four
#   bucket  HOUSHO_IDX_BUCKET=64         indexer grids rounded up to 64 position blocks (for a captured step)
#   all_graph  all + bucket, one step captured and launched again
# The hash of the logits of all rows after the first measured step must be equal in every variant of a batch size.
set -u
MODEL=$1; BIN=$2; OUT=$3; BATCHES=${BATCHES:-"1 2 4 8 16 32"}; CTX=${CTX:-8192}; STEPS=${STEPS:-60}
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() {
    local name=$1 envs=$2; shift 2
    [ -e "$OUT/$name.exit" ] && return
    local n=0; while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 48 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi -i 0 --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    env $envs timeout 1500 "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    echo $? > "$OUT/$name.exit"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$name exit $(cat $OUT/$name.exit) temp_max $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' $OUT/$name.gpu.csv) clock_min $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' $OUT/$name.gpu.csv) | $(grep SPLIT $OUT/$name.txt | sed 's/host_enqueue.*logits_hash/hash/')"
}
for B in $BATCHES; do
    run b${B}_default X=0 --batch $B
    run b${B}_router HOUSHO_ROUTER_NT=auto --batch $B
    run b${B}_scan HOUSHO_MOE_GROUP_SCAN=1 --batch $B
    run b${B}_moe "HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1" --batch $B
    run b${B}_prev "HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4" --batch $B
    run b${B}_all "HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1" --batch $B
    # CUDA graph, two questions: what the bucketed indexer grid costs in the dispatched step (empty blocks), and what a
    # replayed step with all switches takes (timing only: the same step again) and what capture + instantiate costs
    run b${B}_bucket HOUSHO_IDX_BUCKET=64 --batch $B
    run b${B}_all_graph "HOUSHO_STREAM=1 HOUSHO_IDX_BUCKET=64 HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1" --batch $B --graph 1
    run b${B}_default2 X=0 --batch $B
done
echo E2E_SWITCHES2_DONE
