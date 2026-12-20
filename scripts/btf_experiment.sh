#!/bin/bash
# The fork comparison registered in docs/btf-experiment-protocol.md: four conditions, two budget arms, two runs.
#   scripts/btf_experiment.sh <model.gguf>
# It refuses to start unless the isolation regression tests and the verification of the binary have passed, and
# unless the binary is the verified one. Conditions, tasks, budgets and order are fixed here; do not edit between runs.
set -u
cd "$(dirname "$0")/.."
MODEL=$1; BIN=${BIN:-build-btf}; OUT=results/official_benchmarks/dev_btf; V=results/btf/build_btf
gate() { echo "not started: $1"; exit 3; }
python3 - <<'P' || gate "an isolation regression test has not passed (results/btf/isolation)"
import glob, json, sys
fs = glob.glob("results/btf/isolation/*.json")
sys.exit(0 if len(fs) >= 11 and all(json.load(open(f))["failed"] == 0 and json.load(open(f))["passed"] > 0 for f in fs) else 1)
P
python3 - <<'P' || gate "the isolation test has not passed in a trial container made by Harbor for every task (results/btf/isolation_harbor)"
import glob, json, sys
fs = glob.glob("results/btf/isolation_harbor/*.json")
sys.exit(0 if len(fs) >= 8 and all(json.load(open(f)).get("failed") == 0 and json.load(open(f)).get("passed", 0) > 0 for f in fs) else 1)
P
# state inheritance on the GPU: a fork continues bit-identically to a clean context (test_correctness_native), and
# every branch of a budgeted fork starts from the lead's pages and recurrent state (btf_test)
for t in same_output test_correctness_native test_agent_native ledger_test btf_test; do [ "$(cat $V/$t.exit 2>/dev/null)" = 0 ] || gate "$t has not passed on $BIN ($V)"; done
[ "$(sha256sum $BIN/housho-serve | cut -d' ' -f1)" = "$(grep '^sha256' $V/binary.txt | cut -d' ' -f2)" ] || gate "$BIN/housho-serve is not the verified binary"
for p in queue_ledger.sh repeat_D.sh follow_up.sh; do pgrep -x $p > /dev/null && gate "the registered queue is still running ($p)"; done
mkdir -p $OUT
export HOUSHO_MOE_GROUP=16 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=12
for RUN in 1 2; do
    [ $RUN = 1 ] && ORDER="AIRN AIRS BTFR30 BTFS30" || ORDER="BTFS30 BTFR30 AIRS AIRN"       # reversed in the second run
    for ARM in tok time; do
        # tok: every task stops at 40,000 generated tokens (lead, plans, branches, evaluations, findings) or at the
        # task's time limit, whichever is first. time: the task's time limit only; the fork's bound is the same 12,000.
        [ $ARM = tok ] && O='{"token_budget":40000}' || O='{"btf_task_tokens":40000}'
        for C in $ORDER; do
            JOB=pilot_btf_${ARM}_${C}_r$RUN
            [ -e "$OUT/$JOB/summary.json" ] && continue
            while pgrep -x housho-serve > /dev/null; do sleep 5; done
            BIN=$BIN JOB=$JOB OPTIONS=$O SERVE_ARGS="--prefill-chunk 1024" SEQS=48 CTX=65536 OUT_LADDER=$OUT scripts/run_terminal_bench.sh "$MODEL" pilot $C 8 1
            python3 scripts/summarize_harbor_job.py "$OUT/$JOB" > "$OUT/$JOB/summary.txt" 2>&1 || true
            python3 -I scripts/failure_analysis.py "$OUT/$JOB" > /dev/null || true
            echo "$JOB done ($(date -Is))"
        done
    done
done
echo BTF_EXPERIMENT_DONE
