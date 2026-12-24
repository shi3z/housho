#!/bin/bash
# muse-int: the scheduler / engine / server path with the KV ring ON (HOUSHO_MUSE_KV_RING=1), tc + fast attention.
#  (a) trace_replay, 4 concurrent sessions of the p8 trace, 12 turns each (contexts cross the 2,048 window many times,
#      compactions release and rebuild contexts), greedy: per-session and per-turn hashes of the generated tokens must be
#      identical ring off vs on. Page-table check, poison and bookkeeping invariants on in both runs.
#  (b) housho-serve with the ring on: functional checks of scripts/muse_serve_check.py (smoke, session, concurrent, fork).
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/ringsched
W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v2; SV=$S/int/bin/housho-serve.v2
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR $SV
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=16 HOUSHO_KV_POISON=1 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_CHECK=1
for r in 0 1; do
  HOUSHO_MUSE_KV_RING=$r HOUSHO_MUSE_KV_VERBOSE=1 timeout 400 $TR $M $W/tests/data/traces/load_default_p8.trace.json --max-sessions 4 --max-turns 12 --no-tool-wait --ctx-per-seq 32768 \
     --out $O/replay_ring$r.json --label ring$r > $O/replay_ring$r.txt 2> $O/replay_ring$r.err
  echo "trace_replay ring $r: exit $? $(date -Is) gpu $($Q)"; grep -E "KV ring|^RESULT|^AGENT" $O/replay_ring$r.txt $O/replay_ring$r.err | cut -c1-420
done
python3 - $O <<'PY'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/replay_ring{r}.json")) for r in (0, 1))
ok = a["errors"] == 0 and b["errors"] == 0 and a["complete"] and b["complete"]
n = 0
for x, y in zip(a["per_session"], b["per_session"]):
    same = x["hash"] == y["hash"] and x["turn_hashes"] == y["turn_hashes"] and x["generated"] == y["generated"]
    n += len(x["turn_hashes"]); ok = ok and same
    print(f"  session {x['id']}: turns {x['turns']}, generated {x['generated']}, prompt {x['prompt']}, compactions {x['compactions']}: ring off vs on {'IDENTICAL' if same else 'DIFFERENT'}")
print("engine memory ring on:", json.dumps(b["engine_memory"])[:900])
print(f"RING_SCHED_REPLAY {'OK' if ok else 'FAILED'}: {len(a['per_session'])} sessions, {n} turns, whole-run hash {a['hash']} / {b['hash']}")
PY
echo "---- (b) server with the ring on"
unset HOUSHO_KV_CHECK
HOUSHO_MUSE_KV_RING=1 $SV --model $M --seqs 10 --ctx-per-seq 16384 --snapshots 2 --port 8193 --data $O/serve_data > $O/server.log 2>&1 &
PID=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8193/v1/stats > /dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 2; done
curl -s -m 5 http://127.0.0.1:8193/v1/stats | python3 -c "import json,sys; s=json.load(sys.stdin); print('stats at start:', {k: s.get(k) for k in ('architecture','kv_free_positions','kv_total_positions','state_seats')})"
timeout 420 python3 -I $W/scripts/muse_serve_check.py --server http://127.0.0.1:8193 --out $O/serve_check smoke session concurrent fork 2>&1 | grep -E "^CHECK|^\[|Traceback|Error" | cut -c1-300
echo "serve check exit ${PIPESTATUS[0]}"
curl -s -m 5 http://127.0.0.1:8193/v1/stats | python3 -c "import json,sys; s=json.load(sys.stdin); print('stats at end:', {k: s.get(k) for k in ('kv_free_positions','kv_total_positions','live_contexts','mem_waits','decode_tokens','prefill_tokens')})"
kill $PID; wait $PID 2>/dev/null
tail -n 3 $O/server.log | cut -c1-300
echo "end $(date -Is) gpu $($Q)"
