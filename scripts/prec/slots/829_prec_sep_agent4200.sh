#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 829_prec_sep_agent4200 agent4200 p9 60 file:scripts/prec/arms/sep.txt): set "file:scripts/prec/arms/sep.txt"
# on the prompt agent4200: 7 arms, one process each, final residual dumped. Not a timing.
# <= 8 min. DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$P/prompts/agent4200.ids.txt
BIN=$P/bin/muse_diag_dump.p9
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
run() { # output name, environment...
    local n=$1; shift
    if [ -n "${DRY:-}" ]; then echo "dry: $n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    mkdir -p $P/runs/agent4200/$n || exit 3
    env "$@" nice -n 10 timeout 60 $BIN $M $IDS $P/runs/agent4200/$n --dump --layers 51 > $P/runs/agent4200/$n.log 2>&1
    echo "EXIT $n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/agent4200/$n.log) $(grep -m1 -o 'K/V of [0-9]* layers' $P/runs/agent4200/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run sep_attn_tc HOUSHO_MUSE_ATTN=tc
run sep_k HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run sep_v HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run sep_kv HOUSHO_MUSE_KV_LO=all
run sep_lin HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined
run sep_lin_k HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run sep_lin_v HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
