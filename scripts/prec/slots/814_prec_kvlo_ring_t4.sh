#!/bin/bash
# Precision study, stage 2: the K/V machinery under HOUSHO_MUSE_KV_LO=all + HOUSHO_MUSE_TC_SPLIT=all (two float16
# planes per layer, both pools), model truncated to 4 layers (3 sliding + 1 full; the pages do not depend on the
# depth): ring vs non-ring identity in mixed chunkings, clean references, fork / snapshot / eviction (host tier)
# matrix in both modes, a random stress with a small window against a shadow model. Every comparison is of the bits of
# all logits against a clean execution under the same switches. <= 15 min. DRY=1: files and environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_kv_ring_check.p5
K=$P/ring/t4lo
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT|HOUSHO_MUSE_KV_LO|what\(\)"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
mkdir -p $K || exit 3
E="HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_BUDGET=positions"
run() { # name, seconds, arguments
    local name=$1 to=$2; shift 2
    if [ -n "${DRY:-}" ]; then echo "dry: $name timeout $to: $E $BIN --layers 4 $*"; env $E true || echo "BAD ENV"; return; fi
    echo "=== $name: $*"
    env $E nice -n 10 timeout $to $BIN $M --ids $IDS --out $K --layers 4 "$@" > $K/$name.log 2>&1
    echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$name.log | sort | uniq -c | sort -rn | cut -c1-400 | head -12
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run ident 200 --mode ident
run clean 150 --mode clean --many 16
run matrix_ring1 200 --mode matrix --ring 1 --many 16
run matrix_ring0 150 --mode matrix --ring 0 --many 16
run stress_w200 180 --mode stress --ring 1 --window 200 --ops 800 --seed 1
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
