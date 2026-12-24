#!/bin/bash
# Muse Glimmer precision diagnosis (branch muse-diag): teacher-forced pass of the 2,675-token prompt with dumps of
# K, V, attention output and the residual after both branches of every layer and position (env HOUSHO_MUSE_KV_F32=0).
export OMP_NUM_THREADS=8
BIN=/tmp/claude-1000/s/361883821474/scratchpad/musediag/bin/muse_diag_dump.v1
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
OUT=/home/shi3z/git/housho-ext/muse-study/ref/diag/gpu_f16
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
env HOUSHO_MUSE_KV_F32=0 nice -n 10 timeout 840 $BIN $M $IDS $OUT --dump --special 0,1102,1420,1856,1882,1883,1914,2047,2048,2049,2410,2420,2441,2674 --tbt 1300 2>&1
echo "EXIT $?"
echo "end $(date -Is) gpu $($Q)"
