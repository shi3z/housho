#!/bin/bash
# Precision study, stage 2: the high-precision arm (split products joined + two-plane K/V, ring on) under the
# scheduler and its capacity. (a) prefix_wait_test (GPU): single flight of a shared prefix, cancel / release / pause of
# the creator, nested prefixes: replies equal to the run with the switch off. (b) trace_replay, 4 agent sessions x 8
# turns with poison and page-table checks: ring off vs ring on, hashes of every turn. (c) capacity, 4-layer model
# (pages do not depend on the depth), 61.57 GiB pool (9,700 pages of 104 planes): private sequences of 8,192 /
# 32,768 / 49,152 positions that fit. <= 14 min. DRY=1: files and environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
W=/home/shi3z/git/housho-prec
PW=$P/bin/prefix_wait_test.p8; TR=$P/bin/trace_replay.p8; RC=$P/bin/muse_kv_ring_check.p8
O=$P/arm/sched
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
E="HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_VERBOSE=1"
T=$W/tests/data/traces/load_default_p8.trace.json
[ -x $PW ] && [ -x $TR ] && [ -x $RC ] && [ -r $M ] && [ -r $T ] || { echo "missing file"; exit 3; }
mkdir -p $O || exit 3
if [ -n "${DRY:-}" ]; then env $E true && echo "dry: env ok: $E"; exit 0; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $PW $TR $RC
echo "---- (a) single flight, cancel, release, pause"
env $E HOUSHO_NATIVE_KV_GIB=16 nice -n 10 timeout 240 $PW $M --n 16 > $O/pwt.log 2>&1; echo "EXIT pwt $? $(date -Is) gpu $($Q)"
grep -E "^CASE|^PREFIX|OK|FAIL|rror|HOUSHO_MUSE_KV_LO" $O/pwt.log | sort | uniq -c | cut -c1-240 | head -30
echo "---- (b) agent sessions, ring off vs on"
for r in 0 1; do
  env $E HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=24 HOUSHO_KV_POISON=1 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_CHECK=1 HOUSHO_MUSE_KV_RING=$r nice -n 10 timeout 170 $TR $M $T --max-sessions 4 --max-turns 8 --no-tool-wait --ctx-per-seq 32768 \
     --out $O/replay_ring$r.json --label ring$r > $O/replay_ring$r.txt 2> $O/replay_ring$r.err
  echo "trace_replay ring $r: exit $? $(date -Is) gpu $($Q)"; grep -E "KV ring|^RESULT" $O/replay_ring$r.txt $O/replay_ring$r.err | cut -c1-380
done
python3 - $O <<'PY'
import json, sys
try:
    a, b = (json.load(open(f"{sys.argv[1]}/replay_ring{r}.json")) for r in (0, 1))
    ok = a["errors"] == 0 and b["errors"] == 0 and a["complete"] and b["complete"]
    n = 0
    for x, y in zip(a["per_session"], b["per_session"]):
        same = x["hash"] == y["hash"] and x["turn_hashes"] == y["turn_hashes"] and x["generated"] == y["generated"]
        n += len(x["turn_hashes"]); ok = ok and same
        print(f"  session {x['id']}: turns {x['turns']}, generated {x['generated']}, prompt {x['prompt']}: ring off vs on {'IDENTICAL' if same else 'DIFFERENT'}")
    print(f"ARM_SCHED_REPLAY {'OK' if ok else 'FAILED'}: {len(a['per_session'])} sessions, {n} turns, whole-run hash {a['hash']} / {b['hash']}")
except Exception as e:
    print("ARM_SCHED_REPLAY FAILED:", e)
PY
echo "---- (c) capacity"
for ctx in 8192 32768 49152; do
  env $E nice -n 10 timeout 110 $RC $M --ids $X/ref/long2675.hf_ids.txt --out $O --layers 4 --mode cap --ctx $ctx --ring 1 --pages 9700 > $O/cap_$ctx.log 2>&1
  echo "EXIT cap $ctx $? $(date -Is)"; grep -E "^CAP|EXCEPTION|one sequence" $O/cap_$ctx.log | cut -c1-420
done
echo "end $(date -Is) gpu $($Q)"
