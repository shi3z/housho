#!/bin/bash
# CUDA graph on the real decode path (HOUSHO_GRAPH=1): continuous generation, every step's tokens fed back, positions
# advancing. For each case the same run without the graph gives the reference: the hash over all tokens of all
# measured steps must be equal.   scripts/graph_decode.sh <model.gguf> <build dir> <out dir>
#   fixed batch:    1, 8, 16, 32 sequences at 8,192 positions, 400 steps
#   varying batch:  32 sequences, each step decodes 24..32 of them, rotating (--vary 8); 16 sequences, 8..16 (--vary 8)
#   short context:  8 sequences from 1,024 positions, 1,400 steps (dense attention first, then the indexer starts)
# Recorded: tok/s, graph captures / reuses / cache size, capture time, device memory taken by the graphs.
set -u
MODEL=$1; BIN=$2; OUT=$3
SW="HOUSHO_STREAM=1 HOUSHO_IDX_BUCKET=64 HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1"
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
sha256sum "$BIN/native_cuda_profile" > "$OUT/binary.txt"; git rev-parse HEAD >> "$OUT/binary.txt" 2>/dev/null
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() {
    local name=$1 envs=$2; shift 2
    [ -e "$OUT/$name.exit" ] && return
    local n=0; while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 48 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi -i 0 --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    env $envs timeout 2400 "$BIN/native_cuda_profile" "$MODEL" "$TOK" "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    echo $? > "$OUT/$name.exit"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$name exit $(cat $OUT/$name.exit) temp_max $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' $OUT/$name.gpu.csv) clock_min $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' $OUT/$name.gpu.csv) | $(grep TOKENS $OUT/$name.txt) | $(grep GRAPHSTATS $OUT/$name.txt)"
}
pair() {     # name, then profiler options: default engine, switches, switches + graph
    local name=$1; shift
    run ${name}_default X=0 "$@"
    run ${name}_all "$SW" "$@"
    run ${name}_graph "$SW HOUSHO_GRAPH=1" "$@"
    local a=$(grep -o 'tokens_hash [0-9a-f]*' $OUT/${name}_all.txt) g=$(grep -o 'tokens_hash [0-9a-f]*' $OUT/${name}_graph.txt) d=$(grep -o 'tokens_hash [0-9a-f]*' $OUT/${name}_default.txt)
    if [ -n "$a" ] && [ "$a" = "$g" ] && [ "$a" = "$d" ]; then echo "COMPARE $name: tokens equal in the three runs"; else echo "COMPARE $name: TOKENS DIFFER (default '$d' all '$a' graph '$g')"; echo "STOP"; echo GRAPH_DECODE_DONE; exit 1; fi
}
pair fixed_b1 --batch 1 --context 8192 --steps 400
pair fixed_b8 --batch 8 --context 8192 --steps 400
pair fixed_b16 --batch 16 --context 8192 --steps 400
pair fixed_b32 --batch 32 --context 8192 --steps 400
pair vary_b32 --batch 32 --context 8192 --steps 400 --vary 8
pair vary_b16 --batch 16 --context 8192 --steps 400 --vary 8
pair short_b8 --batch 8 --context 1024 --steps 1400
echo GRAPH_DECODE_DONE
