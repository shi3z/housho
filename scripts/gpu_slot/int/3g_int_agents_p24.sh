#!/bin/bash
# muse-int, REAL AGENTS (development measurement, not an official score): the 8 Terminal-Bench 2.0 pilot tasks x 3 (24 trials, all running at once: a second wave of trials would not fit the 3,600 s slot) through
# Harbor with the HOUSHO agent, concurrency cap 26 (Docker address pool), Muse Glimmer with its official sampling (1.0 / 0.95 / 64) and the
# template's default reasoning effort (xhigh). Protocol of scripts/load_compare.sh (old model): mode D, 20,000 generated
# tokens per session, server --prefill-chunk 1024, 48 places, 65,536 positions per sequence; the old model's thinking
# budget does not exist for Muse. Official task definitions, limits and verifiers unchanged. Default kernels (tc + fast
# attention), KV ring off (48 GiB pool = 968k positions). Exempt from the 20-minute slot limit; hard timeout 3240 s (the slot runner stops a script after 3,600 s).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=results/muse-int/agents; JOB=muse_p24
cd $W || exit 1
[ -e $OUT/$JOB/summary.json ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q); docker networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 70 ] && break; sleep 10; done
sha256sum $S/int/bin_serve/housho-serve
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_MUSE_KV_RING=0
BIN=$S/int/bin_serve PORT=8191 OUT_LADDER=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=4 EXPERIENCE=$OUT/$JOB/experience HARBOR_MODEL=housho/muse-glimmer-1.5-30b-int4-q4_k \
  OPTIONS='{"token_budget":20000}' SERVE_ARGS="--prefill-chunk 1024" timeout -s INT 3240 scripts/run_terminal_bench.sh $M pilot D 26 3
RC=$?; grep -q muse-glimmer $OUT/$JOB/stats_before.json || echo "WRONG SERVER: stats_before.json is not from a Muse housho-serve"
echo "run script exit $RC $(date -Is) gpu $($Q)"
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "docker after: networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
cat $OUT/$JOB/command.txt
python3 scripts/summarize_harbor_job.py $OUT/$JOB > $OUT/$JOB/summary.txt 2>&1; head -c 2600 $OUT/$JOB/summary.txt
python3 -I scripts/agent_reasoning_report.py $OUT/$JOB --json $OUT/$JOB/reasoning.json
python3 scripts/time_budget.py $OUT/$JOB --out $OUT/_analysis 2>&1 | head -n 45 | cut -c1-400
grep -ciE "error|exception|nan" $OUT/$JOB/serve.log; tail -n 4 $OUT/$JOB/serve.log | cut -c1-300
echo "end $(date -Is) gpu $($Q)"
