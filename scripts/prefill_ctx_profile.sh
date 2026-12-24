#!/bin/bash
# Prompt evaluation at a given context length: what one step of 1,024 tokens costs when the sequence already holds
# L - 1,024 positions, for L = 8,192 .. 65,536, default engine and all kernel switches.
#   scripts/prefill_ctx_profile.sh <model.gguf> [build dir = build-graph] [out dir]
# Per L (c<L>_<name>.*):
#   pre_default, pre_all             plain runs: ms per step and tok/s of the last step only (--prefill-window)
#   pre_default_nsys, pre_all_nsys   the same under Nsight Systems, capture limited to that step -> kernel time by kernel
#   membw                            streaming read / write / copy rate of the card (native_cuda_kernel_bench membw), started
#                                    right after pre_all_nsys without a cooling wait: the reference for bytes / kernel time
#   pre_stats                        all switches with the engine's attention counter on (positions attended, unique rows,
#                                    overlap between consecutive rows, indexer path); its times are not used
#   dec<B>_all, dec<B>_all_nsys      decode side for comparison: B sequences (default 32) at the same L, all switches
# summary.txt (scripts/prefill_ctx_summary.py): per L ms per step, kernel time by group, K/V/indexer bytes per step by
# formula and counted, bytes / kernel time of the attention and indexer kernels against the measured streaming rate.
# Engine limits: native_cuda_profile sizes the engine from --context (max_positions = L + steps + 80, KV pages of 64
# positions = L / 64 + per-sequence spares; at L = 65,536: 1.8 GiB of pages, attention workspace about 0.8 GiB), so no
# further option is needed up to the checkpoint's 262,144 positions; the engine needs about 64 GiB of free GPU memory.
# Every run waits until GPU 0 is below 68 C (at most WAIT_S seconds, default 300), and logs temperature, clocks, power
# and clock event reasons at 1 Hz (<name>.gpu.csv); the summary reports them for the measured window. A finished run
# (<name>.exit) is skipped, so an interrupted pass can be resumed with the same out dir. The GPU must be free (FORCE=1 to
# run anyway). Environment: CTXS, WINDOW (steps in the window, default 1), DECODE_BATCH (0: no decode runs), DECODE_STEPS,
# TOKENS (a file of token ids, e.g. a real prompt; default: a synthetic sequence, whose block selection need not be typical).
set -u
MODEL=$1; BIN=${2:-build-graph}; OUT=${3:-results/native_cuda/prefill_ctx_$(date +%Y%m%d_%H%M%S)}
CTXS=${CTXS:-"8192 16384 32768 49152 65536"}; WINDOW=${WINDOW:-1}; DECODE_BATCH=${DECODE_BATCH:-32}; DECODE_STEPS=${DECODE_STEPS:-20}; WAIT_S=${WAIT_S:-300}
SW="HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1 HOUSHO_IDX_BUCKET=64"
HERE=$(dirname "$0")
mkdir -p "$OUT"
TOK=${TOKENS:-$OUT/tokens.txt}; [ -e "$TOK" ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > "$TOK"
Q=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks.mem,clocks_throttle_reasons.active
temp() { nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
busy=$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)
if [ -n "$busy" ] && [ "${FORCE:-0}" != 1 ]; then echo "GPU 0 is in use, not running: $busy"; exit 3; fi
run() { # name, env assignments, under nsys (0/1), steps for the breakdown, wait for 68 C (0/1), command...
    local name=$1 envs=$2 nsys=$3 steps=$4 cool=$5; shift 5
    [ -e "$OUT/$name.exit" ] && { echo "$name: done before"; return; }
    local waited=0
    if [ "$cool" = 1 ]; then while [ "$(temp)" -ge 68 ] && [ $waited -lt "$WAIT_S" ]; do sleep 5; waited=$((waited+5)); done; fi
    nvidia-smi -i 0 --query-gpu=$Q --format=csv -l 1 > "$OUT/$name.gpu.csv" 2>/dev/null & local mon=$!
    local t0; t0=$(date +%s)
    if [ "$nsys" = 1 ]; then
        env $envs timeout 1800 nsys profile -o "$OUT/$name" --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none --cpuctxsw=none \
            "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    else
        env $envs timeout 1800 "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
    fi
    echo $? > "$OUT/$name.exit"; echo $(( $(date +%s) - t0 )) > "$OUT/$name.wall_s"
    sleep 1; kill $mon 2>/dev/null; wait $mon 2>/dev/null
    if [ "$nsys" = 1 ] && [ -f "$OUT/$name.nsys-rep" ]; then
        nsys export -q true --type sqlite --force-overwrite true -o "$OUT/$name.sqlite" "$OUT/$name.nsys-rep" > /dev/null 2>> "$OUT/$name.err"
        python3 "$HERE/nsys_step_breakdown.py" "$OUT/$name.sqlite" "$steps" > "$OUT/$name.breakdown.txt" 2>&1
        [ -s "$OUT/$name.sqlite" ] && rm -f "$OUT/$name.nsys-rep"
    fi
    echo "$name exit $(cat "$OUT/$name.exit") wall $(cat "$OUT/$name.wall_s") s waited ${waited} s | $(grep -h 'RESULT prefill_window\|RESULT batch\|FAILED' "$OUT/$name.txt" | head -n 1)" | tee -a "$OUT/runs.log"
}
P="$BIN/native_cuda_profile"
for L in $CTXS; do
    PRE="$P $MODEL $TOK --context $L --batch 2 --prefill 1 --prefill-window $WINDOW"
    run c${L}_pre_default X=0 0 "$WINDOW" 1 $PRE
    run c${L}_pre_all "$SW" 0 "$WINDOW" 1 $PRE
    run c${L}_pre_default_nsys X=0 1 "$WINDOW" 1 $PRE
    run c${L}_pre_all_nsys "$SW" 1 "$WINDOW" 1 $PRE
    [ -x "$BIN/native_cuda_kernel_bench" ] && run c${L}_membw X=0 0 1 0 "$BIN/native_cuda_kernel_bench" membw
    run c${L}_pre_stats "$SW" 0 "$WINDOW" 1 $PRE --attn-stats 1
    if [ "$DECODE_BATCH" -gt 0 ]; then
        DEC="$P $MODEL $TOK --context $L --batch $DECODE_BATCH --steps $DECODE_STEPS"
        run c${L}_dec${DECODE_BATCH}_all "$SW" 0 "$DECODE_STEPS" 1 $DEC
        run c${L}_dec${DECODE_BATCH}_all_nsys "$SW" 1 "$DECODE_STEPS" 1 $DEC
    fi
done
python3 "$HERE/prefill_ctx_summary.py" "$OUT" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo PREFILL_CTX_DONE
