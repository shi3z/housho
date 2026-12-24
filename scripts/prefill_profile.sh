#!/bin/bash
# Where the GPU time of prompt evaluation goes: one sequence, 8,192 tokens in chunks of 1,024 (8 steps), default
# engine and all kernel switches, each once plain (speed) and once under Nsight Systems (kernel time per step).
#   scripts/prefill_profile.sh <model.gguf> [build dir = build-switches-1223] [out dir]
set -u
MODEL=$1; BIN=${2:-build-switches-1223}; OUT=${3:-results/native_cuda/prefill_profile_$(date +%Y%m%d_%H%M%S)}
SW="HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1"
mkdir -p "$OUT"; TOK=$OUT/tokens.txt; python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() { local name=$1 envs=$2 nsys=$3
    local n=0; while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 68 ] && [ $n -lt 60 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi -i 0 --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    if [ $nsys = 1 ]; then
        env $envs timeout 1500 nsys profile -o "$OUT/$name" --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none --cpuctxsw=none \
            "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context 8192 --batch 2 --prefill 1 > "$OUT/$name.txt" 2> "$OUT/$name.err"
    else
        env $envs timeout 1500 "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context 8192 --batch 2 --prefill 1 > "$OUT/$name.txt" 2> "$OUT/$name.err"
    fi
    echo $? > "$OUT/$name.exit"; kill $mon 2>/dev/null; wait $mon 2>/dev/null
    if [ $nsys = 1 ] && [ -f "$OUT/$name.nsys-rep" ]; then
        nsys export -q true --type sqlite --force-overwrite true -o "$OUT/$name.sqlite" "$OUT/$name.nsys-rep" > /dev/null 2>> "$OUT/$name.err"
        python3 "$(dirname "$0")/nsys_step_breakdown.py" "$OUT/$name.sqlite" 8 > "$OUT/$name.breakdown.txt" 2>&1
        [ -s "$OUT/$name.sqlite" ] && rm -f "$OUT/$name.nsys-rep"
    fi
    echo "$name exit $(cat $OUT/$name.exit) | $(grep 'RESULT prefill' $OUT/$name.txt) | clock_min $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' $OUT/$name.gpu.csv)" | tee -a "$OUT/summary.txt"
}
run default X=0 0
run all "$SW" 0
run default_nsys X=0 1
run all_nsys "$SW" 1
