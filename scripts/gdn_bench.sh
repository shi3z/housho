#!/bin/bash
# Recurrent state update micro-benchmark (tests/gdn_update_bench.cu) at 8, 16 and 32 sequences.
#   scripts/gdn_bench.sh <build dir> <out dir>
# Each run: waits until GPU 0 is below 68 C (at most WAIT_S seconds, default 600; the wait is recorded), records
# temperature / clock / power / throttle reasons before and after (<out>/b<B>.gpu_before.csv, .gpu_after.csv) and at 1 Hz
# during the run (<out>/b<B>.gpu.csv). The GPU must be free: with another compute process on GPU 0 the script stops
# (FORCE=1 to run anyway; the times are then worthless).
# Environment: BATCHES ("8 16 32"), REPS (30), EXTRA (further options of gdn_update_bench, e.g. "--scatter 1 --bufs 48").
set -u
BIN=$1; OUT=$2; BATCHES=${BATCHES:-"8 16 32"}; REPS=${REPS:-30}; EXTRA=${EXTRA:-}; WAIT_S=${WAIT_S:-600}
mkdir -p "$OUT"
Q=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active
smi() { nvidia-smi -i 0 --query-gpu=$Q --format=csv "$@"; }
temp() { nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
busy=$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)
if [ -n "$busy" ] && [ "${FORCE:-0}" != 1 ]; then echo "GPU 0 is in use, not running: $busy"; exit 3; fi
for B in $BATCHES; do
    name=b$B
    waited=0; while [ "$(temp)" -ge 68 ] && [ $waited -lt "$WAIT_S" ]; do sleep 5; waited=$((waited+5)); done
    smi > "$OUT/$name.gpu_before.csv"
    smi -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & mon=$!
    # shellcheck disable=SC2086
    timeout 1800 "$BIN/gdn_update_bench" --batch $B --reps $REPS $EXTRA > "$OUT/$name.txt" 2> "$OUT/$name.err"
    echo $? > "$OUT/$name.exit"
    smi > "$OUT/$name.gpu_after.csv"
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$name exit $(cat "$OUT/$name.exit") | waited ${waited}s | before: $(tail -n 1 "$OUT/$name.gpu_before.csv") | after: $(tail -n 1 "$OUT/$name.gpu_after.csv")"
    echo "$name | max temp $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' "$OUT/$name.gpu.csv") C, min clock $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' "$OUT/$name.gpu.csv") MHz"
done
for B in $BATCHES; do grep -h "^GDNB" "$OUT/b$B.txt" 2>/dev/null; done
echo GDN_BENCH_DONE
