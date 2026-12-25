#!/bin/bash
# Precision study, stage 3: speed of the third configuration "j3_28" under the scheduler with an agent trace
# (trace_replay, fixed policy, 4 sessions x 6 turns, 3,503 steps: prompt chunks and decode rows mixed as the trace
# has them), against the default: default, j3_28, default (same binary p15, ring on, no poison or check switches).
# Hot card expected (the queue keeps it at 80-84 C); temperature and clock printed. <= 10 min. DRY=1: files only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
W=/home/shi3z/git/housho-prec
TR=$P/bin/trace_replay.p15
O=$P/arm/replay_speed
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
C3="HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27"
T=$W/tests/data/traces/load_default_p8.trace.json
[ -x $TR ] && [ -r $M ] && [ -r $T ] || { echo "missing file"; exit 3; }
mkdir -p $O || exit 3
if [ -n "${DRY:-}" ]; then env $C3 true && echo "dry: env ok: $C3"; exit 0; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR
rp() { # name, environment...
  local n=$1; shift
  echo "==== REPLAY $n: $* | before: $($Q)"
  env "$@" HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=24 nice -n 10 timeout 185 $TR $M $T --max-sessions 4 --max-turns 6 --no-tool-wait --ctx-per-seq 32768 \
     --out $O/replay_$n.json --label $n > $O/replay_$n.txt 2> $O/replay_$n.err
  echo "EXIT $n $? | after: $($Q)"; grep -E "^RESULT" $O/replay_$n.txt | cut -c1-420
}
rp default_a HOUSHO_MUSE_ATTN=fast
rp j3_28 $C3
rp default_b HOUSHO_MUSE_ATTN=fast
python3 - $O <<'PY'
import json, sys
try:
    r = {n: json.load(open(f"{sys.argv[1]}/replay_{n}.json")) for n in ("default_a", "j3_28", "default_b")}
    for n, j in r.items():
        print(f"  {n}: errors {j['errors']}, complete {j['complete']}, whole-run hash {j['hash']}")
except Exception as e:
    print("REPLAY_SPEED summary failed:", e)
PY
echo "end $(date -Is) gpu $($Q)"
