#!/bin/bash
# Whole-model speed, attention kernel fast (default kernel): decode rows of 8 / 32 / 64 sequences with private K/V, contexts 2K / 8K / 32K.
# One arm = one process, started at <= 68 C (bounded wait); temperature, clock, throttle reasons and power are
# sampled every 2 s DURING the load into <tag>.smi and summarised. < 10 min. DRY=1: arguments and files only (no GPU).
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
QF=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used
BIN=$S/spa/bin/muse_attn_forkgrid.v11
O=$S/spa/speed
mkdir -p $O || exit 3
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
ARGS="--mode forkdec --prefix 2048,8192,32768 --private 0 --seqs 8,32,64 --distinct --ref-ctx 0 --kv-gib 46 --steps 8 --cool-max 20"
if [ -n "${DRY:-}" ]; then $BIN $M $IDS $ARGS --dry-run | tail -2; echo "dry run EXIT ${PIPESTATUS[0]}"; exit 0; fi
q() { nvidia-smi -i 0 --query-gpu=$QF --format=csv,noheader; }
echo "start $(date -Is) gpu $(q)"; sha256sum $BIN
for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done
echo "after waiting for <= 68 C: $(date -Is) gpu $(q)"
( while :; do echo "$(date +%s), $(q)"; sleep 2; done ) > $O/decode_plain_fast.smi &
SP=$!
HOUSHO_MUSE_ATTN=fast nice -n 10 timeout 440 $BIN $M $IDS $ARGS 2>&1 | tee $O/decode_plain_fast.log
echo "EXIT ${PIPESTATUS[0]}"
kill $SP 2>/dev/null
python3 - $O/decode_plain_fast.smi <<'PY'
import sys
rows = [l.strip().split(", ") for l in open(sys.argv[1]) if l.count(",") >= 5]
t = [int(r[1]) for r in rows]; c = [int(r[2].split()[0]) for r in rows]; w = [float(r[4].split()[0]) for r in rows]
print("DURING LOAD (%d samples, 2 s): temperature %d..%d C, clock %d..%d MHz, samples below 1,400 MHz %d, throttle reasons %s, power mean %.0f W max %.0f W" % (
    len(rows), min(t), max(t), min(c), max(c), sum(x < 1400 for x in c), sorted({r[3] for r in rows}), sum(w) / len(w), max(w)))
PY
echo "end $(date -Is) gpu $(q)"
