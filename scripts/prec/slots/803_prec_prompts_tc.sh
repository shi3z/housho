#!/bin/bash
# Precision study, task 5: the additional prompts (code1500, ja3100, agent4200, doc8700) and the generation positions
# (genseed + 400 greedy tokens, generated here by the default configuration, then teacher-forced and checked token
# by token against the chunked pass) with the Tensor-Core linears: D = default (float16 K/V), C = float32 K/V
# (diagnosis). Final residual of every position (tests/muse_diag_dump --dump --layers 51). Not a timing.
# DRY=1: files and directories only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
P=/home/shi3z/git/housho-ext/muse-study/ref/prec
BIN=$P/bin/muse_diag_dump.p2
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] || { echo "missing file"; exit 3; }
for n in code1500 ja3100 agent4200 doc8700 genseed; do [ -r $P/prompts/$n.ids.txt ] || { echo "missing prompt $n"; exit 3; }; done
free_gb=$(df -BG --output=avail /home/shi3z | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 66 ] || { echo "not enough free disk: $free_gb GB"; exit 3; }
run() { # seconds, prompt ids file, output name, extra tool arguments (quoted), environment...
    local t=$1 ids=$2 n=$3 extra=$4; shift 4
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t ids $ids extra '$extra' env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $* $extra"
    env "$@" nice -n 10 timeout $t $BIN $M $ids $P/runs/$n --dump --layers 51 $extra 2>&1 | tee $P/runs/$n.log | grep -E "muse_diag_dump|positions,|PREFILL|first difference|greedy|DONE|rror" | tail -6 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
    rm -f $P/runs/$n/L51.k.f32 $P/runs/$n/L51.v.f32 $P/runs/$n/L51.att.f32 $P/runs/$n/L51.xa.f32
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run 40 $P/prompts/genseed.ids.txt genseed/D "--gen 400"
if [ -z "${DRY:-}" ]; then
    [ -s $P/runs/genseed/D/gen_ids.txt ] || { echo "no generation"; exit 4; }
    cp $P/runs/genseed/D/gen_ids.txt $P/prompts/gen615.ids.txt
fi
run 60 $P/prompts/gen615.ids.txt gen615/D "--tbt 215"
run 40 $P/prompts/gen615.ids.txt gen615/C "" HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
for n in code1500 ja3100 agent4200; do
    run 40 $P/prompts/$n.ids.txt $n/D ""
    run 60 $P/prompts/$n.ids.txt $n/C "" HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
done
run 90 $P/prompts/doc8700.ids.txt doc8700/D ""
run 200 $P/prompts/doc8700.ids.txt doc8700/C "" HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
