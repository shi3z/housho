#!/bin/bash
# Precision study, stage 2: the high-precision arm (split products joined + two-plane K/V) under the scheduler,
# repeat of part (b) of slot 819 whose 170 s limit was too short (27 of 32 turns done at 120 s on a GPU at 84-85 C,
# 1,185-1,200 MHz): trace_replay, 4 agent sessions x 6 turns with poison and page-table checks, ring off vs ring on,
# hashes of every turn. <= 11 min. DRY=1: files and environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
W=/home/shi3z/git/housho-prec
TR=$P/bin/trace_replay.p8
O=$P/arm/sched2
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
E="HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_VERBOSE=1"
T=$W/tests/data/traces/load_default_p8.trace.json
[ -x $TR ] && [ -r $M ] && [ -r $T ] || { echo "missing file"; exit 3; }
mkdir -p $O || exit 3
if [ -n "${DRY:-}" ]; then env $E true && echo "dry: env ok: $E"; exit 0; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR
for r in 0 1; do
  ( while sleep 2; do nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; done > $O/mem_ring$r.txt ) & smp=$!
  env $E HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=24 HOUSHO_KV_POISON=1 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_CHECK=1 HOUSHO_MUSE_KV_RING=$r nice -n 10 timeout 300 $TR $M $T --max-sessions 4 --max-turns 6 --no-tool-wait --ctx-per-seq 32768 \
     --out $O/replay_ring$r.json --label ring$r > $O/replay_ring$r.txt 2> $O/replay_ring$r.err
  rc=$?; kill $smp 2>/dev/null; wait $smp 2>/dev/null
  echo "trace_replay ring $r: exit $rc $(date -Is) gpu $($Q); peak memory.used $(sort -n $O/mem_ring$r.txt | tail -1) MiB (pool budget 24 GiB)"; grep -E "KV ring|^RESULT" $O/replay_ring$r.txt $O/replay_ring$r.err | cut -c1-380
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
echo "end $(date -Is) gpu $($Q)"
