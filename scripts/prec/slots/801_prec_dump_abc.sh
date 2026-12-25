#!/bin/bash
# Precision study, task 1: per-layer dumps (K, V, att, xa, xf of every layer and position; tests/muse_diag_dump --dump)
# of the 2,675-token prompt for the configurations A (scalar linears, float32 K/V), B (scalar, float16 K/V) and
# C (Tensor-Core linears, float32 K/V), all with the reference attention arithmetic; D (default) exists already and is
# rerun here without dumps for the logits at the control positions. 9.3 GB per dump, durable directory. Not a timing.
# DRY=1: files and directories only.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
O=/home/shi3z/git/housho-ext/muse-study/ref/prec/dump
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
BIN=$S/spa/bin/muse_diag_dump.v10
SP=872,964,1856,1882,2078,2420,2441,1021,1883,2674,666,1420,2040,11,58,332,375,379,701,707,740,764,801,813,837,1003,1004,1055,1071,1136,1185,1222,1269,1425,1443,1625,1631,1684,1738,1806,1860,1866,1876,2034,2126,2246,2380,2416,2433,2442,2511,2595,2635
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
free_gb=$(df -BG --output=avail /home/shi3z | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 92 ] || { echo "not enough free disk: $free_gb GB"; exit 3; }
run() { # seconds, name, dump flag, environment...
    t=$1; n=$2; d=$3; shift 3
    mkdir -p $O/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t $d env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout $t $BIN $M $IDS $O/$n $d --special $SP 2>&1 | tee $O/$n.log | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run 250 A --dump HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
run 250 B --dump HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_ATTN=ref
run 250 C --dump HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
run 100 D_logits --count HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=ref
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
