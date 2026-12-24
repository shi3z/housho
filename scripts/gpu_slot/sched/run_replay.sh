#!/bin/bash
# muse-sched, SYNTHETIC LOAD on the GPU: one trace replay (tests/trace_replay.cpp) of load_default_p32 (27 sessions of
# the OLD model's real agents, replicated) on the Muse engine under one scheduling policy. See README.md for the runs.
#   run_replay.sh <run id>
# One run is at most 18 minutes: cool-down to 68 C (at most 10 min of waiting is NOT counted in the slot by the queue's
# convention; shorten COOL_TRIES if it is), no turn starts after 840 s, hard stop at 1,080 s.
# Environment (all optional): W repository root, BIN trace_replay binary of this branch, OUT result directory,
# MODEL the GGUF file, KV_GIB pool size (56), COOL_C (68).
set -u
ID=${1:?run id (see README.md)}
W=${W:-$(cd "$(dirname "$0")/../../.." && pwd)}
BIN=${BIN:-$W/build/trace_replay}
O=${OUT:-$W/results/muse-sched/gpu}
M=${MODEL:-/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
TR=$W/tests/data/traces/load_default_p32.trace.json
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
unset HOUSHO_DECODE_BATCH HOUSHO_DECODE_ROWS_MAX HOUSHO_STEP_BUDGET_MS HOUSHO_SCHED_AGING HOUSHO_SCHED_MAX_WAIT_S HOUSHO_STEP_COST HOUSHO_PREFILL_POLICY HOUSHO_STATE_SEATS
ARGS=""; LIMIT=840
case "$ID" in
  s54a_default)        AG=54;  TURNS=5 ;;
  s54b_srpt)           AG=54;  TURNS=5; ARGS="--prefill-policy 1" ;;
  s54c_budget250_srpt) AG=54;  TURNS=5; ARGS="--prefill-policy 1"; export HOUSHO_STEP_BUDGET_MS=250 ;;
  s54d_batch32)        AG=54;  TURNS=5; export HOUSHO_DECODE_BATCH=32 ;;
  s54e_aging400)       AG=54;  TURNS=5; export HOUSHO_STEP_BUDGET_MS=400 HOUSHO_SCHED_AGING=1 ;;
  s54f_srpt_t840)      AG=54;  TURNS=0; ARGS="--prefill-policy 1" ;;
  s108a_default)       AG=108; TURNS=3 ;;
  s108b_srpt)          AG=108; TURNS=3; ARGS="--prefill-policy 1" ;;
  s108c_budget250_srpt) AG=108; TURNS=3; ARGS="--prefill-policy 1"; export HOUSHO_STEP_BUDGET_MS=250 ;;
  s108d_batch64_srpt)  AG=108; TURNS=3; ARGS="--prefill-policy 1"; export HOUSHO_DECODE_BATCH=64 ;;
  s256a_default)       AG=256; TURNS=2 ;;
  s256b_srpt)          AG=256; TURNS=2; ARGS="--prefill-policy 1" ;;
  s256c_budget250_srpt) AG=256; TURNS=2; ARGS="--prefill-policy 1"; export HOUSHO_STEP_BUDGET_MS=250 ;;
  s256d_batch128_srpt) AG=256; TURNS=2; ARGS="--prefill-policy 1"; export HOUSHO_DECODE_BATCH=128 ;;
  *) echo "unknown run id $ID"; exit 2 ;;
esac
REP=$(( (AG + 26) / 27 ))
mkdir -p "$O"
echo "start $ID $(date -Is) gpu $($Q)"; sha256sum "$BIN"; git -C "$W" log --oneline -1
for i in $(seq 1 ${COOL_TRIES:-60}); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le ${COOL_C:-68} ] && break; sleep 10; done
echo "after cooling: $(date -Is) gpu $($Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=${KV_GIB:-56} HOUSHO_MUSE_KV_RING=1 HOUSHO_MUSE_KV_VERBOSE=1 HOUSHO_STEP_LOG=$O/$ID.steps.txt
env | grep -E "^HOUSHO_" | sort | tr '\n' ' '; echo
timeout 1080 "$BIN" "$M" "$TR" --replicate $REP --agents $AG --max-turns $TURNS --ctx-per-seq 32768 --time-limit $LIMIT $ARGS \
  --out "$O/$ID.json" --label "$ID" > "$O/$ID.txt" 2> "$O/$ID.err"
echo "trace_replay exit $? $(date -Is) gpu $($Q)"
grep -E "KV ring|trace_replay:|scheduler:|  +[0-9]+ s:" "$O/$ID.err" | cut -c1-300
grep -E "^RESULT" "$O/$ID.txt" | cut -c1-900
echo "errors: $(grep -c ERROR "$O/$ID.txt")"
python3 -I "$W/scripts/replay_report.py" "$O/$ID.json"
python3 -I "$W/scripts/fit_step_model.py" "$O/$ID.steps.txt" --json "$O/$ID.fit.json" | head -n 4
echo "end $ID $(date -Is) gpu $($Q)"
