#!/bin/bash
# What the fixed cost of a decode step consists of, and what dispatch alone costs.
#   scripts/fixed_cost_profile.sh <model.gguf> <build dir> <out dir> [batches] [context] [steps]
# Per batch size, five runs of the same steady decode steps (no kernel differs between them):
#   disp0   current dispatch on the default stream, no profiler      -> ms/step, host enqueue time, wait time
#   disp1   current dispatch on a stream of its own, no profiler     -> control for the two graph runs
#   graph   one captured step launched again as a CUDA graph         -> what execution control alone is worth
#   nsys_disp, nsys_graph   the first and third under Nsight Systems -> kernel time, idle gaps, API time, copies
# The graph launches the same step again (same positions): a timing of dispatch, not a generation. The hash of the
# logits after the first step must be equal in disp0, disp1 and graph. Temperature, clock, power and the clock event
# reasons are sampled every second during each run (<name>.gpu.csv); a run starts at 70 C or below (or after 4 min).
set -u
MODEL=$1; BIN=$2; OUT=$3; BATCHES=${4:-"1 4 8 16 32"}; CTX=${5:-8192}; STEPS=${6:-60}
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() { # name, env assignment, extra args..., optionally under nsys
    local name=$1 envs=$2 nsys=$3; shift 3
    local n=0; while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 48 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    local t0=$(date +%s)
    if [ "$nsys" = 1 ]; then
        env $envs timeout 1500 nsys profile -o "$OUT/$name" --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none --cpuctxsw=none \
            "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    else
        env $envs timeout 1500 "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    fi
    echo $? > "$OUT/$name.exit"; echo $(( $(date +%s) - t0 )) > "$OUT/$name.wall_s"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    if [ "$nsys" = 1 ] && [ -f "$OUT/$name.nsys-rep" ]; then
        nsys export -q true --type sqlite --force-overwrite true -o "$OUT/$name.sqlite" "$OUT/$name.nsys-rep" > /dev/null 2>> "$OUT/$name.err"
        python3 "$(dirname "$0")/nsys_step_breakdown.py" "$OUT/$name.sqlite" $STEPS > "$OUT/$name.breakdown.txt" 2>&1
        [ -s "$OUT/$name.sqlite" ] && rm -f "$OUT/$name.nsys-rep"
    fi
    echo "$name exit $(cat $OUT/$name.exit) wall $(cat $OUT/$name.wall_s) s | $(grep SPLIT $OUT/$name.txt)"
}
for B in $BATCHES; do
    run b${B}_disp0 HOUSHO_STREAM=0 0 --batch $B
    run b${B}_graph HOUSHO_STREAM=1 0 --batch $B --graph 1
    run b${B}_disp1 HOUSHO_STREAM=1 0 --batch $B
    run b${B}_nsys_disp HOUSHO_STREAM=0 1 --batch $B
    run b${B}_nsys_graph HOUSHO_STREAM=1 1 --batch $B --graph 1
done
echo FIXED_COST_DONE
