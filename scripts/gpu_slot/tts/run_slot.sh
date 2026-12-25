#!/bin/bash
# One GPU slot of the test-time scaling evaluation (docs/test-time-scaling-protocol.md): one batch of tasks under one arm.
# DEVELOPMENT MEASUREMENT, never an official score. Official task definitions, time limits, resource limits and
# verifiers are used unchanged (Harbor enforces them); the arm's own budget per task (TTS_WALL_S) is smaller.
#
#   scripts/gpu_slot/tts/run_slot.sh <slot id> <arm: A | A16 | B | Bself | C | D> <task,task,...> [tasks at once: 4]
#   DRY=1 scripts/gpu_slot/tts/run_slot.sh ...      CPU dry run: checks everything below, starts nothing, uses no GPU
#
# What a slot does: waits until the GPU is at 68 C or below, starts ONE housho-serve (default model, bare defaults,
# HOUSHO_PREFIX_WAIT=1), runs the batch through Harbor with the arm's `tts` option, samples GPU temperature / clock /
# power / utilisation every 10 s and host load every 28 s, stops the server, writes summary and slot.json.
# Length: at most TTS_WALL_S + 1,500 s after the cool-down (3,600 + 1,500 = 5,100 s: 0.18 x the official limit of 28,800 s).
# Sequences decoding at once: tasks at once x attempts per task; refused above 16.
set -u
ID=${1:?slot id}; ARM=${2:?arm}; TASKS=${3:?tasks}; N=${4:-4}
W=$(cd "$(dirname "$0")/../../.." && pwd); cd "$W" || exit 1
WALL=${TTS_WALL_S:-3600}; K=${TTS_K:-4}
TB=${TB:-$HOME/git/housho-ext/terminal-bench-4.1.0}
OUT=${OUT:-results/tts/gpu}; JOB=tts_$ID; PORT=${PORT:-8191}; BIN=${BIN:-build-native}
COOL=${COOL_C:-68}; HARD=$((WALL + 1500))
case $ARM in
    A|A16) TTS="{\"arm\":\"A\",\"wall_s\":$WALL}"; ROWS=$N ;;
    B)     TTS="{\"arm\":\"B\",\"k\":$K,\"wall_s\":$WALL,\"select\":\"verify\"}"; ROWS=$((N * K)) ;;
    Bself) TTS="{\"arm\":\"B\",\"k\":$K,\"wall_s\":$WALL,\"select\":\"self\"}"; ROWS=$((N * K)) ;;
    C)     TTS="{\"arm\":\"C\",\"wall_s\":$WALL,\"rounds\":2}"; ROWS=$N ;;
    D)     TTS="{\"arm\":\"D\",\"wall_s\":$WALL,\"switches\":2}"; ROWS=$N ;;
    *) echo "unknown arm $ARM"; exit 2 ;;
esac
[ -n "${TTS_EXTRA:-}" ] && TTS="${TTS%\}},$TTS_EXTRA}"          # development slots only: further tts options, e.g. '"attempt_share":0.6'
if [ "$ROWS" -gt 16 ]; then echo "refused: $N tasks x attempts = $ROWS sequences at once (limit 16)"; exit 2; fi
# the task sets are the registered ones, every task of the slot is in ONE of them, and the budget is inside the official limit
python3 -I scripts/tts_select_tasks.py --tasks "$TB/tasks" --check benchmarks/terminal_bench/tts_sets.json || exit 3
python3 -I - "$TB/tasks" "$TASKS" "$WALL" "$ID" <<'EOF' || exit 3
import json, os, sys, tomllib
tb, tasks, wall, sid = sys.argv[1], sys.argv[2].split(","), float(sys.argv[3]), sys.argv[4]
sets = json.load(open("benchmarks/terminal_bench/tts_sets.json"))
which = {("development" if t in sets["development"] else "evaluation" if t in sets["evaluation"] else None) for t in tasks}
if None in which or len(which) != 1: sys.exit(f"refused: the tasks of a slot must all be in the development set or all in the evaluation set: {which}")
if (sid[0] == "d") != (which == {"development"}): sys.exit("refused: slot ids starting with d are development slots, all others evaluation slots")
for t in tasks:
    lim = tomllib.load(open(os.path.join(tb, t, "task.toml"), "rb"))["agent"]["timeout_sec"]      # metadata only
    if wall + 300 > lim: sys.exit(f"refused: the arm's budget {wall:.0f} s does not fit in the official limit of {t} ({lim:.0f} s)")
print(f"tasks: {len(tasks)} of the {which.pop()} set; budget {wall:.0f} s per task inside the official limits")
EOF
# the option string is one the adapter accepts
PYTHONPATH=benchmarks/harness python3 -I -c "
import json, sys; sys.path.insert(0, 'benchmarks/harness'); from housho_tts import Tts
cfg = json.loads(sys.argv[1]); Tts('http://x', 'x', None, '/app', {}, cfg); print('tts option accepted:', json.dumps(cfg))" "$TTS" || exit 3
CMD="BIN=$BIN PORT=$PORT OUT=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=$((N + 6)) TTS='$TTS' SERVE_ARGS='--prefill-chunk 1024' timeout -s INT $HARD scripts/run_terminal_bench.sh default list:$TASKS D $N 1"
if [ -n "${DRY:-}" ]; then
    echo "DRY RUN (no GPU, no server, no container): slot $ID, arm $ARM, $N tasks at once, $ROWS sequences at most, hard stop after $HARD s"
    echo "  would wait for the GPU to be at $COOL C or below, then run:"
    echo "  HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=${KV_GIB:-48} $CMD"
    echo "  results: $OUT/$JOB (summary.json, trials.csv, slot.json), $OUT/${JOB}_gpu.csv, $OUT/${JOB}_hostload.txt"
    command -v harbor > /dev/null || echo "  note: harbor is not on PATH here"
    [ -x "$BIN/housho-serve" ] || echo "  note: $BIN/housho-serve is not built here (BIN=<dir> selects another)"
    exit 0
fi
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used --format=csv,noheader"
[ -e "$OUT/$JOB/summary.json" ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is taken by another program: not started"; exit 5; fi
mkdir -p "$OUT/$JOB"
echo "start $(date -Is) gpu $($Q); containers $(docker ps -q | wc -l); memory available $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GB; load $(cut -d' ' -f1-3 /proc/loadavg)"
for i in $(seq 1 240); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le "$COOL" ] && break; sleep 10; done
T0C=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)
if [ "$T0C" -gt "$COOL" ]; then echo "the GPU did not cool to $COOL C in 40 minutes ($T0C C): not started"; rmdir "$OUT/$JOB" 2>/dev/null; exit 7; fi
echo "cooled: $($Q)"; sha256sum "$BIN/housho-serve"
( echo "unix_s,temperature_c,clock_sm_mhz,power_w,utilization,memory_used"; while true; do echo "$(date +%s),$($Q | tr -d ' ')"; sleep 10; done ) > "$OUT/${JOB}_gpu.csv" 2>/dev/null &
GL=$!
( while true; do echo "$(date +%s) load $(cut -d" " -f1-3 /proc/loadavg) idle $(vmstat 1 2 | tail -1 | awk '{print $15}') memfree_gb $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) containers $(docker ps -q | wc -l)"; sleep 28; done ) > "$OUT/${JOB}_hostload.txt" 2>/dev/null &
HL=$!
( while true; do sleep 30; curl -sf -m 5 "http://127.0.0.1:$PORT/v1/stats" 2>/dev/null | tr -d '\n'; echo; done ) > "$OUT/${JOB}_stats.jsonl" 2>/dev/null &
SL=$!
export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=${KV_GIB:-48} HOUSHO_MUSE_STEP_STATS=1
T0=$(date +%s)
BIN=$BIN PORT=$PORT OUT=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=$((N + 6)) EXPERIENCE=$OUT/$JOB/experience TTS="$TTS" SERVE_ARGS="--prefill-chunk 1024" \
    timeout -s INT $HARD scripts/run_terminal_bench.sh default "list:$TASKS" D "$N" 1
RC=$?
T1=$(date +%s)
kill $GL $HL $SL 2>/dev/null
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "run script exit $RC $(date -Is) gpu $($Q); containers after: $(docker ps -q | wc -l); sandbox helpers left: $(docker ps --format '{{.Names}}' | grep -c '^housho-sbx-')"
python3 scripts/summarize_harbor_job.py "$OUT/$JOB" > "$OUT/$JOB/summary.txt" 2>&1; head -c 1500 "$OUT/$JOB/summary.txt"
python3 -I - "$OUT" "$JOB" "$ID" "$ARM" "$TASKS" "$N" "$WALL" "$T0" "$T1" "$T0C" "$RC" "$TTS" <<'EOF'
import csv, json, subprocess, sys
out, job, sid, arm, tasks, n, wall, t0, t1, t0c, rc, tts = sys.argv[1:13]
rows = [r for r in csv.DictReader(open(f"{out}/{job}_gpu.csv")) if r.get("temperature_c", "").isdigit()]
num = lambda r, k: float("".join(ch for ch in r[k] if ch.isdigit() or ch == ".") or 0)
gpu = {"samples": len(rows)}
if rows:
    gpu.update(temperature_c_start=int(t0c), temperature_c_max=max(int(r["temperature_c"]) for r in rows), clock_mhz_min=min(num(r, "clock_sm_mhz") for r in rows),
               clock_mhz_max=max(num(r, "clock_sm_mhz") for r in rows), power_w_mean=round(sum(num(r, "power_w") for r in rows) / len(rows), 1),
               utilization_mean=round(sum(num(r, "utilization") for r in rows) / len(rows), 1), samples_at_or_above_83c=sum(int(r["temperature_c"]) >= 83 for r in rows))
json.dump({"schema": "housho-tts-slot-1", "slot": sid, "arm": arm, "tasks": tasks.split(","), "tasks_at_once": int(n), "wall_budget_s": float(wall), "tts": json.loads(tts),
           "slot_wall_s": int(t1) - int(t0), "run_exit": int(rc), "gpu": gpu, "source": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "note": "development measurement, not an official score"}, open(f"{out}/{job}/slot.json", "w"), indent=1)
print("slot.json:", json.dumps(gpu))
EOF
echo "end $(date -Is) gpu $($Q)"
