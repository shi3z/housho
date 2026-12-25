#!/bin/bash
# The Parallel Web Research benchmark on an RTX 3090 (24 GB). NEVER RUN: the machine this work was done on has no
# RTX 3090 (its second GPU is an 8 GB card that cannot hold the 30B model). This script is what would run it; it is
# untested on real hardware, and the K/V budget below is an estimate (weights of the Q4_K file take about 18 GiB of
# the 24 GiB, which leaves a few GiB for K/V: expect N <= 8, and less sharing headroom than on the A100).
#   run_3090.sh <research_bench binary> <output dir> [cells] [KV GiB]
set -u
BIN=${1:?research_bench binary}; OUT=${2:?output dir}; CELLS=${3:-share_dedup:4,indep:4,share:4,seq:4,share_dedup:2,indep:2,share:2,seq:2,share_dedup:1,seq:1,share_dedup:8,share:8,indep:8}
W=$(cd "$(dirname "$0")/../../.." && pwd)
IDX=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i "3090" | head -1 | cut -d, -f1)
if [ -z "$IDX" ]; then echo "not run: hardware absent (no RTX 3090 in this machine)"; exit 3; fi
mkdir -p "$OUT/q"
"$W/scripts/gpu_slot/research/gen_slot.sh" "$OUT/q" research_3090 "$CELLS" 18470 900 --deadline 400 > /dev/null
# the generated slot addresses GPU 0 and the shared scratch directory: point both at this run
sed -i "s#nvidia-smi -i 0#nvidia-smi -i $IDX#g; s#^S=.*; W=#S=$OUT; W=#" "$OUT/q/research_3090.sh"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX BIN=$BIN KV_GIB=${4:-3} bash "$OUT/q/research_3090.sh" 2>&1 | tee "$OUT/research_3090.log"
