#!/bin/bash
# (v4 binary: the page-table check also counts the pages one row reads per layer and the pages its sequence holds; adds a reuse run)
# muse-int, tc + fast attention: fork / snapshot / eviction matrix with the ring ON against the clean executions (whole
# model), then the random stress with a shadow reference and the three negative controls (4-layer truncation).
export OMP_NUM_THREADS=8 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1
S=/tmp/claude-1000/s/361883821474/scratchpad; K=$S/int/ring
BIN=$S/int/bin/muse_kv_ring_check.v4
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="muse kv check|^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|^REUSE|^CTX|^GEN|^gen:|STOPPED|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-1900 | head -24; }
grep -q "MUSE_KV_RING_CHECK clean ok" $K/full/clean.log || { echo "SKIPPED: no clean references"; exit 4; }
run full matrix_ring1 600 --mode matrix --ring 1 --many 4
run t4 stress_w200_s2 300 --layers 4 --mode stress --ring 1 --window 200 --ops 4000 --seed 2
echo "--- negative controls: each of the three must end FAILED / EXCEPTION"
run t4 reuse 400 --layers 4 --mode reuse
echo "end $(date -Is) gpu $($Q)"
