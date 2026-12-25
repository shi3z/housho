#!/bin/bash
# Kernel-level measurements that need no hardware counters, and the end-to-end check of each switch.
#   scripts/kernel_bench.sh <model.gguf> <build dir> <out dir>
#   membw             read / write / copy throughput of the device (reference for bytes per second of a kernel)
#   gdn               recurrent state update alone, 1..32 sequences, every variant, bit comparison with the engine's
#   dense_{default,auto}   Q8 dense product alone, HOUSHO_Q8_NB unset and =auto: time per launch, results hash (must be equal)
#   e2e_b<B>_{default,auto}   steady decode steps of the whole model, same two settings: ms/step and logits hash (must be equal)
# A switch is judged by the e2e rows, not by the kernel rows. Every run starts at 70 C or below (or after 4 min) and
# has its own 1 Hz log of temperature, clock, power and clock event reasons (<name>.gpu.csv). A finished run (.exit) is skipped.
set -u
MODEL=$1; BIN=$2; OUT=$3; BATCHES=${BATCHES:-"1 4 8 16 32"}; CTX=${CTX:-8192}; STEPS=${STEPS:-60}
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active
run() { # name, env assignments ("-" for none), command...
    local name=$1 envs=$2; shift 2
    [ -e "$OUT/$name.exit" ] && { echo "$name: done before"; return; }
    local n=0; while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 48 ]; do sleep 5; n=$((n+1)); done
    nvidia-smi --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    if [ "$envs" = "-" ]; then timeout 1500 "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"; else env $envs timeout 1500 "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"; fi
    echo $? > "$OUT/$name.exit"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$name exit $(cat $OUT/$name.exit) | max temp $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' $OUT/$name.gpu.csv) C, min clock $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' $OUT/$name.gpu.csv) MHz"
}
run membw - "$BIN/native_cuda_kernel_bench" membw
run gdn - "$BIN/native_cuda_kernel_bench" gdn
DT="blk.0.attn_qkv.weight blk.0.attn_gate.weight"
run dense_default - "$BIN/native_cuda_dense_check" "$MODEL" $DT
run dense_auto HOUSHO_Q8_NB=auto "$BIN/native_cuda_dense_check" "$MODEL" $DT
for B in $BATCHES; do
    run e2e_b${B}_default - "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS --batch $B
    run e2e_b${B}_auto HOUSHO_Q8_NB=auto "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS --batch $B
    run e2e_b${B}_default2 - "$BIN/native_cuda_profile" "$MODEL" "$TOK" --context $CTX --steps $STEPS --batch $B
done
grep -h "MEMBW\|^GDN" "$OUT"/membw.txt "$OUT"/gdn.txt 2>/dev/null
grep -h "HASH\|TIME\|invariance" "$OUT"/dense_default.txt "$OUT"/dense_auto.txt 2>/dev/null
for B in $BATCHES; do for m in default auto default2; do echo "e2e_b${B}_$m $(grep SPLIT $OUT/e2e_b${B}_$m.txt 2>/dev/null)"; done; done
echo KERNEL_BENCH_DONE
