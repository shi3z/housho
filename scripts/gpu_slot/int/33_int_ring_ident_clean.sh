#!/bin/bash
# muse-int (muse-kv merged), default kernels = tc products + fast attention: ring vs non-ring bit identity on the whole
# model (7,270 positions, mixed chunkings), then the clean reference executions for the matrix. Poison + table check on.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad; K=$S/int/ring
BIN=$S/int/bin/muse_kv_ring_check.v2
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|^REUSE|^CTX|^GEN|^gen:|STOPPED|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-600 | head -24; }
run full ident 520 --mode ident
grep -q "MUSE_KV_RING_CHECK ident ok" $K/full/ident.log || { echo "SKIPPED clean: ident did not pass"; exit 4; }
run full clean 600 --mode clean --many 4
echo "end $(date -Is) gpu $($Q)"
