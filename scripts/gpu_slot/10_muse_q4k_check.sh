#!/bin/bash
# Q4_K kernels on real Muse tensors against the CPU decoder (branch muse). < 2 GiB VRAM, about a minute.
export OMP_NUM_THREADS=4
B=/home/shi3z/git/housho-muse/build
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
echo "start $(date -Is) gpu $(nvidia-smi -i 0 --query-gpu=temperature.gpu,memory.used --format=csv,noheader)"
sha256sum $B/muse_q4k_check
nice -n 10 timeout 540 $B/muse_q4k_check $M
echo "EXIT $?"
echo "end $(date -Is) gpu $(nvidia-smi -i 0 --query-gpu=temperature.gpu,memory.used --format=csv,noheader)"
