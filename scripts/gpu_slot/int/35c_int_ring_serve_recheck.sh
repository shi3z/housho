#!/bin/bash
# muse-int: after the change of the free-position accounting with the ring (the pool of the full layers counts when the
# window pool holds every slot's window): 2 sessions x 8 turns of the p8 trace ring off / on (identical hashes), then the
# server checks with the ring on again. Page-table check and poison on.
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/ringsched2; mkdir -p $O
W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v3; SV=$S/int/bin/housho-serve.v3
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR $SV
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=16 HOUSHO_KV_POISON=1 HOUSHO_MUSE_KV_CHECK=1
for r in 0 1; do
  HOUSHO_MUSE_KV_RING=$r timeout 300 $TR $M $W/tests/data/traces/load_default_p8.trace.json --max-sessions 2 --max-turns 8 --no-tool-wait --ctx-per-seq 32768 --out $O/replay_ring$r.json --label ring$r > $O/replay_ring$r.txt 2> $O/replay_ring$r.err
  echo "trace_replay ring $r: exit $? $(date -Is)"; grep -E "^RESULT" $O/replay_ring$r.txt | cut -c1-330
done
python3 - $O <<'PY'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/replay_ring{r}.json")) for r in (0, 1))
ok = a["errors"] == 0 and b["errors"] == 0 and a["complete"] and b["complete"] and all(x["turn_hashes"] == y["turn_hashes"] for x, y in zip(a["per_session"], b["per_session"]))
print("kv_free_positions at the end, ring off / on:", a["stats"]["kv_free_positions"], b["stats"]["kv_free_positions"])
print(f"RING_SCHED_REPLAY {'OK' if ok else 'FAILED'}: hash {a['hash']} / {b['hash']}")
PY
HOUSHO_MUSE_KV_RING=1 $SV --model $M --seqs 10 --ctx-per-seq 16384 --snapshots 2 --port 8193 --data $O/serve_data > $O/server.log 2>&1 &
PID=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8193/v1/stats > /dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 2; done
curl -s -m 5 http://127.0.0.1:8193/v1/stats | python3 -c "import json,sys; s=json.load(sys.stdin); print('stats at start:', {k: s.get(k) for k in ('architecture','kv_free_positions','kv_total_positions')})"
timeout 300 python3 -I $W/scripts/muse_serve_check.py --server http://127.0.0.1:8193 --out $O/serve_check smoke session concurrent fork 2>&1 | grep -E "^CHECK|Traceback|Error" | cut -c1-300
echo "serve check exit ${PIPESTATUS[0]}"
kill $PID; wait $PID 2>/dev/null
echo "end $(date -Is) gpu $($Q)"
