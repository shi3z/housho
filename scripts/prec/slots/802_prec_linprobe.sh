#!/bin/bash
# Precision study, task 2: linear probe of the default configuration (Tensor-Core linears, float16 K/V) on the
# 2,675-token prompt: at the problem / extra / control positions and in every layer, the real input rows of the 8
# products, the Tensor-Core kernel's output and the scalar kernel's output on the SAME input rows (tests/muse_diag_dump
# --lin, HOUSHO_MUSE_TC_LAYOUT=both). 1.8 GB into the durable directory. Not a timing. DRY=1: files and directories only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
O=/home/shi3z/git/housho-ext/muse-study/ref/prec/lin
BIN=/home/shi3z/git/housho-ext/muse-study/ref/prec/bin/muse_diag_dump.p1
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
POS=872,964,1856,1882,2078,2420,2441,1021,1883,2674,666,1420,2040,11,58,332,375,379,701,707,740,764,801,813,837,1003,1004,1055,1071,1136,1185,1222,1269,1425,1443,1625,1631,1684,1738,1806,1860,1866,1876,2034,2126,2246,2380,2416,2433,2442,2511,2595,2635
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
free_gb=$(df -BG --output=avail /home/shi3z | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 66 ] || { echo "not enough free disk: $free_gb GB"; exit 3; }
mkdir -p $O/D || exit 3
if [ -n "${DRY:-}" ]; then
    echo "dry: lin probe, positions $POS"
    CUDA_VISIBLE_DEVICES= HOUSHO_MUSE_TC_LAYOUT=both timeout 60 $BIN $M $IDS $O/D --lin $POS --lin-layers all --special 872 2>&1 | tail -2
    exit 0
fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
HOUSHO_MUSE_TC_LAYOUT=both nice -n 10 timeout 600 $BIN $M $IDS $O/D --lin $POS --lin-layers all --special 872,964,1856,1882,2078,2420,2441,1021,1883,2674 2>&1 | tee $O/D.log | cut -c1-300
echo "EXIT ${PIPESTATUS[0]}"
cmp $O/D/hash.u64 /home/shi3z/git/housho-ext/muse-study/ref/prec/dump/fast/hash.u64 && echo "LOGIT BITS EQUAL TO THE DEFAULT DUMP (probe does not disturb the pass)"
echo "end $(date -Is) gpu $($Q)"
