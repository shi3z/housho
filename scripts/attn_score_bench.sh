#!/bin/bash
# Attention score kernel micro-benchmark (tests/attn_score_bench.cu): 32 rows (decode at 32 sequences) and 1,024 rows
# (one prefill step of one sequence), the latter for each row-to-row overlap of the attended blocks.
#   scripts/attn_score_bench.sh <build dir> <out dir>
# Each run: waits until GPU 0 is below 68 C (at most WAIT_S seconds, default 600; the wait is recorded), records
# temperature / clock / power / throttle reasons before and after (<out>/<run>.gpu_before.csv, .gpu_after.csv) and at
# 1 Hz during the run (<out>/<run>.gpu.csv). The GPU must be free: with another compute process on GPU 0 the script
# stops (FORCE=1 to run anyway; the times are then worthless).
# Environment: ROWS ("32 1024"), OVERLAPS ("0.9 -1"; -1 = every row draws its blocks independently; rows that are alone
# in their sequence, as in decode, run once), REPS (20), CTX (8192, first position of the step), EXTRA (further options
# of attn_score_bench, e.g. "--only s2c,s3a --seqs 4").
# Memory: about 4.5 GiB of GPU memory at 32 rows (K pool of 32 sequences), 1 GiB at 1,024 rows, with the default CTX.
set -u
BIN=$1; OUT=$2; ROWS=${ROWS:-"32 1024"}; OVERLAPS=${OVERLAPS:-"0.9 -1"}; REPS=${REPS:-20}; CTX=${CTX:-8192}; EXTRA=${EXTRA:-}; WAIT_S=${WAIT_S:-600}
mkdir -p "$OUT"
Q=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active
smi() { nvidia-smi -i 0 --query-gpu=$Q --format=csv "$@"; }
temp() { nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
busy=$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)
if [ -n "$busy" ] && [ "${FORCE:-0}" != 1 ]; then echo "GPU 0 is in use, not running: $busy"; exit 3; fi
names=
for T in $ROWS; do
    first=1
    for OV in $OVERLAPS; do
        if [ "$T" -le 64 ] && [ $first != 1 ]; then continue; fi   # one row per sequence: the overlap has no effect
        first=0
        name=r${T}_o$OV; names="$names $name"
        waited=0; while [ "$(temp)" -ge 68 ] && [ $waited -lt "$WAIT_S" ]; do sleep 5; waited=$((waited+5)); done
        smi > "$OUT/$name.gpu_before.csv"
        smi -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & mon=$!
        # shellcheck disable=SC2086
        timeout 1800 "$BIN/attn_score_bench" --rows $T --overlap $OV --ctx $CTX --reps $REPS $EXTRA > "$OUT/$name.txt" 2> "$OUT/$name.err"
        echo $? > "$OUT/$name.exit"
        smi > "$OUT/$name.gpu_after.csv"
        kill $mon 2>/dev/null; wait $mon 2>/dev/null
        echo "$name exit $(cat "$OUT/$name.exit") | waited ${waited}s | before: $(tail -n 1 "$OUT/$name.gpu_before.csv") | after: $(tail -n 1 "$OUT/$name.gpu_after.csv")"
        echo "$name | max temp $(awk -F', ' 'NR>1{if($2+0>m)m=$2+0}END{print m}' "$OUT/$name.gpu.csv") C, min clock $(awk -F', ' 'NR>1{c=$3+0; if(!m||c<m)m=c}END{print m}' "$OUT/$name.gpu.csv") MHz"
    done
done
for name in $names; do grep -h "^ASB" "$OUT/$name.txt" 2>/dev/null; done
echo ATTN_SCORE_BENCH_DONE
