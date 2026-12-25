#!/usr/bin/env bash
# Prompt/decode split policies of the scheduler on one replayed trace: the same work for every policy, then a table.
#
#   scripts/replay_policies.sh <build dir> <model.gguf> <trace.json> <out dir>
#
# Runs tests/trace_replay once per policy (HOUSHO_PREFILL_POLICY, see src/scheduler/scheduler.cpp), each after the GPU
# has cooled below COOL_C, with a per-step log. The trace is meant to be the 32-agent one
# (tests/data/traces/load_default_p32.trace.json). Environment:
#   POLICIES      space separated; default: the list below ("fixed" is the baseline and must come first)
#   MAX_TURNS     turns replayed per session (default 12: about 20 minutes per policy on the 32-agent trace; 0: all,
#                 about an hour per policy). Every policy does the same turns, so wall time compares directly.
#   TOOL_SCALE    factor on the logged tool waits (default 1; 0: none)
#   REPLICATE     copies of the session set (default 1); with many copies set HOUSHO_STATE_SEATS as for housho-serve
#   COOL_C        start a run only below this GPU temperature (default 68)
#   EXTRA         more arguments for trace_replay
#   HOUSHO_NATIVE_BATCH (default 1024) and HOUSHO_NATIVE_KV_GIB (default 12): as in the measured jobs
# The GPU must be free: this script loads the model once per policy.
set -u
if [ $# -lt 4 ]; then sed -n 2,17p "$0"; exit 2; fi
BUILD=$1; MODEL=$2; TRACE=$3; OUT=$4
POLICIES=${POLICIES:-"fixed decode_first:128 prefill_first:512:2 split:256:4:500 step_target:250:15 adaptive:250:15"}
MAX_TURNS=${MAX_TURNS:-12}
TOOL_SCALE=${TOOL_SCALE:-1}
REPLICATE=${REPLICATE:-1}
COOL_C=${COOL_C:-68}
EXTRA=${EXTRA:-}
export HOUSHO_NATIVE_BATCH=${HOUSHO_NATIVE_BATCH:-1024}
export HOUSHO_NATIVE_KV_GIB=${HOUSHO_NATIVE_KV_GIB:-12}
BIN="$BUILD/trace_replay"
[ -x "$BIN" ] || { echo "no $BIN (cmake --build $BUILD --target trace_replay)" >&2; exit 2; }
mkdir -p "$OUT"
{ echo "date $(date -Is)"; echo "binary $BIN $(sha256sum "$BIN" | cut -c1-16)"; echo "commit $(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null)";
  echo "model $MODEL"; echo "trace $TRACE"; echo "policies $POLICIES"; echo "max_turns $MAX_TURNS tool_scale $TOOL_SCALE replicate $REPLICATE cool_c $COOL_C extra $EXTRA";
  echo "HOUSHO_NATIVE_BATCH=$HOUSHO_NATIVE_BATCH HOUSHO_NATIVE_KV_GIB=$HOUSHO_NATIVE_KV_GIB HOUSHO_STATE_SEATS=${HOUSHO_STATE_SEATS:-unset}"; } > "$OUT/command.txt"

cool_down() {
    while :; do
        t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1)
        [ -z "$t" ] && { echo "nvidia-smi gave no temperature; not waiting" >&2; return; }
        [ "$t" -lt "$COOL_C" ] && { echo "GPU at $t C"; return; }
        echo "GPU at $t C, waiting for below $COOL_C"
        sleep 20
    done
}

for pol in $POLICIES; do
    name=$(echo "$pol" | tr ':' '_')
    cool_down
    echo "=== $pol -> $OUT/$name.json ($(date +%T))"
    HOUSHO_PREFILL_POLICY="$pol" HOUSHO_STEP_LOG="$OUT/$name.steps.log" \
        "$BIN" "$MODEL" "$TRACE" --max-turns "$MAX_TURNS" --tool-scale "$TOOL_SCALE" --replicate "$REPLICATE" --label "$pol" --out "$OUT/$name.json" $EXTRA \
        > "$OUT/$name.txt" 2> "$OUT/$name.err"
    echo "exit $? $(grep '^RESULT' "$OUT/$name.txt" | cut -c1-200)"
done

python3 -I - "$OUT" $POLICIES <<'PY' | tee "$OUT/summary.md"
import json, os, sys
out, pols = sys.argv[1], sys.argv[2:]
runs = []
for p in pols:
    try:
        runs.append((p, json.load(open(os.path.join(out, p.replace(":", "_") + ".json")))))
    except (OSError, ValueError):
        runs.append((p, None))
base = next((r for p, r in runs if r is not None), None)
def same_outputs(r):
    # per session: the hash after the last turn both runs finished
    if r is None or base is None: return "-"
    bad = n = 0
    for a, b in zip(base["per_session"], r["per_session"]):
        k = min(len(a["turn_hashes"]), len(b["turn_hashes"]))
        if k == 0: continue
        n += 1
        bad += a["turn_hashes"][k - 1] != b["turn_hashes"][k - 1]
    return "same (%d)" % n if bad == 0 else "DIFFER %d/%d" % (bad, n)
def steplog(p):
    # mean prompt rows of the steps that carried any, and their mean time
    try:
        rows = [l.split() for l in open(os.path.join(out, p.replace(":", "_") + ".steps.log")) if l[:1] != "#"]
    except OSError:
        return "-", "-"
    pr = [(float(r[1]), int(r[3])) for r in rows if len(r) >= 6 and int(r[3]) > 0]
    return ("%.0f" % (sum(x[1] for x in pr) / len(pr)), "%.0f" % (sum(x[0] for x in pr) / len(pr))) if pr else ("-", "-")
print("| policy | complete | wall s | vs fixed | generated tok/s | prompt tok/s | GPU busy | decoding rows | ms/step | steps pure/mixed/prompt-only | prompt rows per prompt step | ms per prompt step | "
      "TTFT s p50 / p95 / p99 | queue wait s max | TPOT ms p50 / p95 / p99 | inter-token ms p99 / max | completion s p50 / max | temp C start -> max | min clock MHz | outputs vs first |")
print("|" + "---|" * 20)
for p, r in runs:
    if r is None:
        print("| %s | no result |" % p + " |" * 18)
        continue
    s = r["stats"]
    rows, ms = steplog(p)
    print("| %s | %s | %.0f | %.3f | %.1f | %.1f | %.2f | %.1f | %.1f | %d/%d/%d | %s | %s | %.1f / %.1f / %.1f | %.1f | %.0f / %.0f / %.0f | %.0f / %.0f | %.0f / %.0f | %d -> %d | %d | %s |" % (
        p, "yes" if r["complete"] else "NO (%d/%d turns, %d errors)" % (r["turns"], r["turns_in_trace"], r["errors"]), r["wall_s"],
        base["wall_s"] / r["wall_s"] if base else 0, r["generated_tok_s"], r["prompt_tok_s"], r["gpu_busy_share"], r["mean_decode_rows"], r["ms_per_step"],
        s["pure_decode_steps"], s["mixed_steps"], s["prefill_only_steps"], rows, ms, r["ttft_s"]["p50"], r["ttft_s"]["p95"], r["ttft_s"]["p99"], r["queue_s"]["max"],
        r["tpot_ms"]["p50"], r["tpot_ms"]["p95"], r["tpot_ms"]["p99"], r["itl_ms"]["p99"], r["itl_ms"]["max"], r["completion_s"]["p50"], r["completion_s"]["max"],
        r["gpu"]["model_loaded"]["temp_c"], r["gpu"]["max_temp_c"], r["gpu"]["min_sm_clock_mhz"], same_outputs(r)))
print()
print("vs fixed: wall time of the first policy / wall time of this one (above 1: the same work finished sooner). A policy is better only if")
print("this is not below 1 AND TTFT / queue wait did not grow; a lower TPOT with a longer wall or a longer TTFT only moved the work.")
PY
