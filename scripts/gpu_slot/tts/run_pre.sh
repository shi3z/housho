#!/bin/bash
# One GPU slot of the PRELIMINARY five-arm comparison (docs/test-time-scaling-protocol.md, addendum 1): one arm, one
# seed, one budget definition, the six development tasks of the addendum at once. DEVELOPMENT MEASUREMENT on
# development tasks, never an official score and never part of the evaluation. Official task definitions, time
# limits, resource limits and verifiers are used unchanged (Harbor enforces them); the arm's own budget is smaller.
#
#   scripts/gpu_slot/tts/run_pre.sh <slot id> <arm: 1..5> <budget: wall | token> <seed> [token budget T]
#   DRY=1 ...      CPU dry run: every check, no GPU, no server, no container
#
#   arm 1  single agent                               tts arm A
#   arm 2  independent parallel agents                tts arm B, k 4, no task snapshot, cheap selection
#   arm 3  flat sharing                               tts arm F, k 4 (scout's report shared), cheap selection
#   arm 4  hierarchical cooperative                   tts arm H, k 4 in 2 groups, cheap selection
#   arm 5  hierarchical + verification + retry        tts arm H, k 4 in 2 groups, select=verify, retry 1
#   arm 4b as 4, the leads at reasoning strength low (addendum 2)
#   arm 5b as 5 with the leads at low and a critic (rebuttal) between verification and retry (addendum 2)
#   arm C  Adaptive Fork (addendum 3a): the single agent of arm 1 with the session options of the fork; needs PRE_TSTAR
#   arm D  C + independent verification of the finished work (af_verify 1)
#   arm C2 C with the state copied only when a fork is due and more sensitive triggers (addendum 3c; exploratory)
#   budget gpu <G>: equal attributed GPU seconds (gpu_row_share_s of all sessions of the trial), inside the wall budget
#
# The whole script fits in the shared queue's 3,600 s: cool-down (at most 600 s) + server start + budget (1,500 s)
# + official verification (at most 1,200 s for these tasks) and is stopped by itself before the queue would kill it.
set -u
T_SCRIPT=$(date +%s)
ID=${1:?slot id}; ARM=${2:?arm 1..5, 4b, 5b, C, D}; MODE=${3:?wall|token|gpu}; SEED=${4:?seed}; TOK=${5:-0}
W=$(cd "$(dirname "$0")/../../.." && pwd); cd "$W" || exit 1
# PRE_SET=pilot (addendum 3): the calibration set, six of the eight pilot tasks (Terminal-Bench 2.0; never evaluation
# tasks, none is a Terminal-Bench 4.1 task): those whose official agent limit is 1,800 s or more.
SET=${PRE_SET:-tb41dev}
TB=${TB:-$HOME/git/housho-ext/terminal-bench-4.1.0}
if [ "$SET" = pilot ]; then
    TASKS=${PRE_TASKS:-mailman,dna-assembly,install-windows-3.11,rstan-to-pystan,custom-memory-heap-crash,fix-ocaml-gc}
    TDIR=${TB2:-$HOME/git/housho-ext/tb2/terminal-bench}; WALL=${PRE_WALL_S:-1700}; MARGIN=100; VALLOW=${PRE_VERIFY_ALLOW_S:-600}
    OPTIONS=${PRE_OPTIONS:-'{"context_budget":48000,"context_budget_max":48000,"compact_target":0.25,"stable_prefix":true}'}
else
    TASKS=${PRE_TASKS:-layout-config-recreation,bun-sourcemap-leak,wdm-design,roy-polymorph-cn,ks-solver-cpp,coq-block-bound}
    TDIR=$TB/tasks; WALL=${PRE_WALL_S:-1500}; MARGIN=300; VALLOW=0; OPTIONS=${PRE_OPTIONS:-}
fi
N=$(echo "$TASKS" | tr ',' '\n' | wc -l); K=4
OUT=${OUT:-results/tts/gpu}; JOB=tts_$ID; PORT=${PORT:-8191}; BIN=${BIN:-build-native}
COOL=${COOL_C:-68}; COOL_MAX=${COOL_MAX_C:-72}; LIMIT=${QUEUE_LIMIT_S:-3600}
case $MODE in wall) TOK=0 ;; token) [ "$TOK" -gt 0 ] || { echo "budget token needs T"; exit 2; } ;; gpu) [ "$TOK" -gt 0 ] || { echo "budget gpu needs G (attributed GPU seconds)"; exit 2; } ;;
    *) echo "budget must be wall, token or gpu"; exit 2 ;; esac
TTS=$(python3 -I - "$ARM" "$WALL" "$SEED" "$TOK" "$K" "$MODE" <<'EOF'
import json, sys
arm, wall, seed, tok, k = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
cheap = {"select": "self", "attempt_share": 0.92, "verify_share": 0.03}
o = {"1": {"arm": "A"},
     "2": {"arm": "B", "k": k, "task_snapshot": False, **cheap},
     "3": {"arm": "F", "k": k, **cheap},
     "4": {"arm": "H", "k": k, "groups": 2, **cheap},
     "5": {"arm": "H", "k": k, "groups": 2, "select": "verify", "retry": 1, "attempt_share": 0.62, "verify_share": 0.18, "retry_share": 0.15},
     # addendum 2: the leads write their plan at reasoning strength low; 5b adds the critic between verification and retry
     "4b": {"arm": "H", "k": k, "groups": 2, "lead_reasoning": "low", **cheap},
     "5b": {"arm": "H", "k": k, "groups": 2, "lead_reasoning": "low", "select": "verify", "retry": 1, "rebut": True, "scout_share": 0.12, "plan_share": 0.08, "attempt_share": 0.45,
            "verify_share": 0.25, "rebut_share": 0.13, "retry_share": 0.13},
     "C": {"arm": "A"}, "D": {"arm": "A"}, "C2": {"arm": "A"}}[arm]
o.update(wall_s=wall, seed=seed)
if tok and sys.argv[6] == "gpu":
    o["gpu_budget_s"] = tok
elif tok:
    o["token_budget"] = tok
    if o["arm"] in ("F", "H"):
        o["scout_tokens"] = int(0.15 * tok)
    if o["arm"] == "H":
        o["plan_tokens"] = int(0.08 * tok)
    if arm in ("5", "5b"):
        o["verifier_tokens"] = int(0.06 * tok)
print(json.dumps(o, separators=(",", ":")))
EOF
) || { echo "unknown arm $ARM"; exit 2; }
ROWS=$N; [ "$ARM" != 1 ] && ROWS=$((N * K))
case $ARM in C|D|C2)
    # Adaptive Fork: session options on top of the set's (addendum 3a). The fork's bound is a share of T*: of the
    # trial's token grant under budget token, of btf_task_tokens = T* otherwise.
    [ "${PRE_TSTAR:-0}" -gt 0 ] || { echo "arms C and D need PRE_TSTAR (the single agent's generated tokens at W*)"; exit 2; }
    OPTIONS=$(AF_MODE=$MODE python3 -I scripts/gpu_slot/tts/af_options.py "${OPTIONS:-}" "$ARM" "$PRE_TSTAR" "${PRE_AF_EXTRA:-}") || exit 2 ;;
esac
if [ "$ROWS" -gt 26 ]; then echo "refused: $ROWS sessions at once (limit 26)"; exit 2; fi
python3 -I scripts/tts_select_tasks.py --tasks "$TB/tasks" --check benchmarks/terminal_bench/tts_sets.json || exit 3
python3 -I - "$TDIR" "$TASKS" "$WALL" "$LIMIT" "$SET" "$MARGIN" "$VALLOW" <<'EOF' || exit 3
import json, os, sys, tomllib
tb, tasks, wall, limit, kind, margin, vallow = sys.argv[1], sys.argv[2].split(","), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], float(sys.argv[6]), float(sys.argv[7])
sets = json.load(open("benchmarks/terminal_bench/tts_sets.json"))
allowed = sets["pilot_tasks_never_used_for_evaluation"] if kind == "pilot" else sets["development"]
bad = [t for t in tasks if t not in allowed or t in sets["evaluation"]]
if bad: sys.exit(f"refused: not development tasks: {bad} (the preliminary stage never touches an evaluation task)")
vmax = 0
for t in tasks:
    m = tomllib.load(open(os.path.join(tb, t, "task.toml"), "rb"))                               # declared metadata only
    if wall + margin > m["agent"]["timeout_sec"]: sys.exit(f"refused: the budget {wall:.0f} s does not fit in the official limit of {t}")
    vmax = max(vmax, m["verifier"]["timeout_sec"])
# pilot set: the declared verifier limits (1,800-3,600 s) cannot fit; the allowance is what verification took in the earlier
# runs of these tasks. A verification that is still running when the slot stops itself leaves the reward MISSING (not 0).
vfit = vallow if vallow else vmax
if 600 + 150 + wall + vfit > limit: sys.exit(f"refused: cool-down 600 + start 150 + budget {wall:.0f} + verification {vfit:.0f} s does not fit in the queue's {limit:.0f} s")
print(f"tasks: {len(tasks)} development tasks ({kind}); budget {wall:.0f} s inside the official limits; longest official verifier limit {vmax:.0f} s" + (f"; allowance for verification {vallow:.0f} s" if vallow else ""))
EOF
PYTHONPATH=benchmarks/harness python3 -I -c "
import json, sys; sys.path.insert(0, 'benchmarks/harness'); from housho_tts import Tts
cfg = json.loads(sys.argv[1]); Tts('http://x', 'x', None, '/app', {}, cfg); print('tts option accepted:', json.dumps(cfg))" "$TTS" || exit 3
SNAP=$((3 * N + 2))
if [ -n "${DRY:-}" ]; then
    echo "DRY RUN (no GPU, no server, no container): slot $ID, arm $ARM, budget $MODE, seed $SEED, $N tasks at once, $ROWS sessions at most"
    echo "  would wait for the GPU to be at $COOL C or below (at most 600 s; not started above $COOL_MAX C), then run:"
    echo "  HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=${KV_GIB:-48} BIN=$BIN PORT=$PORT OUT=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=$SNAP TTS='$TTS' SERVE_ARGS='--prefill-chunk 1024' TASKS_DIR=$TDIR OPTIONS='$OPTIONS' scripts/run_terminal_bench.sh default list:$TASKS D $N 1"
    [ -x "$BIN/housho-serve" ] || echo "  note: $BIN/housho-serve is not built here (BIN=<dir> selects another)"
    exit 0
fi
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used --format=csv,noheader"
[ -e "$OUT/$JOB/summary.json" ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is taken by another program: not started"; exit 5; fi
[ -x "$BIN/housho-serve" ] || { echo "no server binary at $BIN: not started"; exit 6; }
echo "PRELIMINARY (development tasks; not an official score). slot $ID arm $ARM budget $MODE seed $SEED tts $TTS"
echo "start $(date -Is) gpu $($Q); containers $(docker ps -q | wc -l); memory available $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GB; load $(cut -d' ' -f1-3 /proc/loadavg)"
T0C_BEFORE=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le "$COOL" ] && break; sleep 10; done
T0C=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)
if [ "$T0C" -gt "$COOL_MAX" ]; then echo "the GPU did not cool to $COOL_MAX C in 600 s ($T0C C): not started"; exit 7; fi
echo "cooled: $($Q) after $(( $(date +%s) - T_SCRIPT )) s"; sha256sum "$BIN/housho-serve"
mkdir -p "$OUT/$JOB"
( echo "unix_s,temperature_c,clock_sm_mhz,power_w,utilization,memory_used"; while true; do echo "$(date +%s),$($Q | tr -d ' ')"; sleep 10; done ) > "$OUT/${JOB}_gpu.csv" 2>/dev/null &
GL=$!
( while true; do echo "$(date +%s) load $(cut -d" " -f1-3 /proc/loadavg) idle $(vmstat 1 2 | tail -1 | awk '{print $15}') memfree_gb $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) containers $(docker ps -q | wc -l)"; sleep 28; done ) > "$OUT/${JOB}_hostload.txt" 2>/dev/null &
HL=$!
( while true; do sleep 30; curl -sf -m 5 "http://127.0.0.1:$PORT/v1/stats" 2>/dev/null | tr -d '\n'; echo; done ) > "$OUT/${JOB}_stats.jsonl" 2>/dev/null &
SL=$!
export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=${KV_GIB:-48} HOUSHO_MUSE_STEP_STATS=1
T0=$(date +%s)
HARD=$(( LIMIT - (T0 - T_SCRIPT) - 100 ))                          # stops itself 100 s before the queue would kill the script
BIN=$BIN PORT=$PORT OUT=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=$SNAP EXPERIENCE=$OUT/$JOB/experience TTS="$TTS" SERVE_ARGS="--prefill-chunk 1024" TASKS_DIR="$TDIR" OPTIONS="$OPTIONS" \
    timeout -s INT $HARD scripts/run_terminal_bench.sh default "list:$TASKS" D "$N" 1
RC=$?
T1=$(date +%s)
kill $GL $HL $SL 2>/dev/null
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "run script exit $RC (124: stopped by the slot's own limit of $HARD s) $(date -Is) gpu $($Q); containers after: $(docker ps -q | wc -l); sandbox helpers left: $(docker ps --format '{{.Names}}' | grep -c '^housho-sbx-')"
grep -q muse-glimmer "$OUT/$JOB/stats_before.json" || echo "WRONG SERVER: stats_before.json is not from a Muse housho-serve"
cat "$OUT/$JOB/command.txt" "$OUT/$JOB/binary.txt"
python3 scripts/summarize_harbor_job.py "$OUT/$JOB" > "$OUT/$JOB/summary.txt" 2>&1; head -c 1800 "$OUT/$JOB/summary.txt"; echo
echo "server log lines with error/exception/nan/KV cache is full: $(grep -ciE "error|exception|nan|KV cache is full" "$OUT/$JOB/serve.log")"; tail -n 2 "$OUT/$JOB/serve.log" | cut -c1-300
python3 -I scripts/kv_usage_from_stats.py "$OUT/${JOB}_stats.jsonl" 2>&1 | head -n 12 | cut -c1-300
PRE_SET=$SET PRE_OPTIONS_USED="$OPTIONS" python3 -I - "$OUT" "$JOB" "$ID" "$ARM" "$MODE" "$SEED" "$TOK" "$TASKS" "$WALL" "$T_SCRIPT" "$T0" "$T1" "$T0C_BEFORE" "$T0C" "$RC" "$TTS" <<'EOF'
import csv, glob, json, os, subprocess, sys
out, job, sid, arm, mode, seed, tok, tasks, wall, ts, t0, t1, tb, t0c, rc, tts = sys.argv[1:17]
rows = [r for r in csv.DictReader(open(f"{out}/{job}_gpu.csv")) if r.get("temperature_c", "").isdigit() and int(t0) <= int(r["unix_s"]) <= int(t1)]
num = lambda r, k: float("".join(ch for ch in r[k] if ch.isdigit() or ch == ".") or 0)
gpu = {"samples": len(rows), "temperature_c_before_cooldown": int(tb), "temperature_c_start": int(t0c)}
if rows:
    load = [r for r in rows if num(r, "utilization") >= 50]                                   # samples under load
    steady = load[len(load) // 2:]                                                           # the second half of them: steady state
    mean = lambda rs, k: round(sum(num(r, k) for r in rs) / len(rs), 1) if rs else None
    gpu.update(temperature_c_max=max(int(r["temperature_c"]) for r in rows), clock_mhz_min=min(num(r, "clock_sm_mhz") for r in rows), clock_mhz_max=max(num(r, "clock_sm_mhz") for r in rows),
               clock_mhz_mean_load=mean(load, "clock_sm_mhz"), clock_mhz_mean_steady=mean(steady, "clock_sm_mhz"), temperature_c_mean_steady=mean(steady, "temperature_c"),
               power_w_mean=mean(rows, "power_w"), power_w_mean_load=mean(load, "power_w"), utilization_mean=mean(rows, "utilization"),
               vram_peak_mib=max(num(r, "memory_used") for r in rows), samples_at_or_above_83c=sum(int(r["temperature_c"]) >= 83 for r in rows), samples_under_load=len(load))
# the arms' own records (never a verifier directory): per trial the sessions' roles, statuses and costs, no text
arms = []
for f in sorted(glob.glob(f"{out}/{job}/harbor/*__*/agent/housho_tts.json")):
    try: r = json.load(open(f))
    except Exception: continue
    sel = r.get("selection") or {}
    arms.append({"trial": os.path.basename(os.path.dirname(os.path.dirname(f))), "arm": r.get("arm"), "fallback": r.get("fallback"), "final_session": r.get("final_session"), "final_status": r.get("final_status"),
                 "budget": r.get("budget"), "totals": r.get("totals"), "by_role": r.get("by_role"), "tree": r.get("tree"),
                 "selection": {k: sel.get(k) for k in ("method", "chosen", "reason", "chosen_verdict", "retries", "rebuttal", "processes_at_merge", "judge", "matrix")} | {
                     "candidates": [{k: c.get(k) for k in ("n", "status", "n_changes", "agreement", "verdict", "cross_pass", "cross_fail", "suite_on_own", "generated_tokens", "signature")} for c in sel.get("candidates") or []],
                     "rounds": sel.get("rounds"), "attempts": sel.get("attempts")},
                 "sessions": [{k: s.get(k) for k in ("role", "n", "status", "stopped_by", "granted_tokens", "t_start_s", "wall_s", "generated_tokens", "prompt_rows", "cached_tokens", "shared_levels", "shared_chars",
                                                   "note_chars", "gpu_row_share_s", "turns", "tool_calls", "stalls", "fork")} for s in r.get("sessions") or []],
                 "sandbox_ops": {"n": len(r.get("sandbox_ops") or []), "failed": sum(not o.get("ok") for o in r.get("sandbox_ops") or []), "seconds": round(sum(o.get("s", 0) for o in r.get("sandbox_ops") or []), 1)}})
json.dump({"schema": "housho-tts-pre-slot-1", "slot": sid, "arm5": arm, "budget": mode, "seed": int(seed), "token_budget": int(tok), "tasks": tasks.split(","), "tasks_at_once": len(tasks.split(",")), "task_set": os.environ.get("PRE_SET", "tb41dev"), "session_options": os.environ.get("PRE_OPTIONS_USED", ""),
           "wall_budget_s": float(wall), "tts": json.loads(tts), "slot_wall_s": int(t1) - int(t0), "script_s": int(t1) - int(ts), "cooldown_s": int(t0) - int(ts), "run_exit": int(rc), "gpu": gpu,
           "source": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() + ("+local" if subprocess.run(["git", "diff", "--quiet"]).returncode else ""),
           "trials": arms, "note": "PRELIMINARY development measurement on development tasks, not an official score"}, open(f"{out}/{job}/slot.json", "w"), indent=1)
print("slot.json:", json.dumps(gpu))
for a in arms:
    t = a["totals"] or {}
    print(f"  {a['trial'][:34]:34s} final {a['final_session']}:{a['final_status']} sessions {t.get('sessions')} generated {t.get('generated_tokens')} wall {(a['budget'] or {}).get('wall_used_s')} fallback {a['fallback']} "
          f"sandbox ops failed {a['sandbox_ops']['failed']}/{a['sandbox_ops']['n']} chosen {a['selection'].get('chosen')} verdict {a['selection'].get('chosen_verdict')} tree {json.dumps(a['tree'])[:110]}")
EOF
echo "end $(date -Is) gpu $($Q)"
