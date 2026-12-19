#!/bin/bash
# Whole-model Nsight Systems profile of steady decode steps, by batch size and context length.
#   scripts/nsight_profile.sh <model.gguf> <tokens.txt> <out dir> [batches] [contexts]
# Writes one directory per configuration with the raw nsys reports (CSV) and a line per configuration in
# <out dir>/summary.txt. Configurations that do not fit are recorded as OOM, not skipped.
set -u
MODEL=$1; TOKS=$2; OUT=$3
BATCHES=${4:-"1 16 32 64 128"}
CONTEXTS=${5:-"512 2048 8192 32768"}
BIN=${BIN:-build-native}
STEPS=${STEPS:-30}
COOL=${COOL:-64}
mkdir -p "$OUT"
for L in $CONTEXTS; do for B in $BATCHES; do
    D="$OUT/b${B}_c${L}"; mkdir -p "$D"
    while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "$COOL" ]; do sleep 5; done
    nsys profile -o "$D/profile" --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none --cpuctxsw=none \
        "$BIN/native_cuda_profile" "$MODEL" "$TOKS" --batch "$B" --context "$L" --steps "$STEPS" > "$D/run.txt" 2> "$D/nsys.err"
    echo "exit $?" >> "$D/run.txt"
    nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.active,power.draw --format=csv,noheader >> "$D/run.txt"
    if [ -f "$D/profile.nsys-rep" ]; then
        for R in cuda_gpu_kern_sum cuda_gpu_mem_size_sum cuda_gpu_mem_time_sum cuda_api_sum; do
            nsys stats -q -r $R -f csv --force-export true "$D/profile.nsys-rep" 2>/dev/null | sed '/^Generating\|^Processing\|^$/d' > "$D/$R.csv"
        done
        rm -f "$D/profile.nsys-rep" "$D/profile.sqlite"
    fi
    grep RESULT "$D/run.txt" | tee -a "$OUT/summary.txt"
done; done
