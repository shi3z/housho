#!/bin/bash
# Writes a GPU slot script for one real-agent run (development measurement, not an official score).
#   gen_agent_run.sh <script name> <job> <out dir under results/muse-int> <concurrent> <attempts> <context budget> \
#                    <seqs> <kv gib> <serve bin dir> '<extra session options, e.g. ,"reasoning":"low">' '<extra exports>' '<title>'
# The pilot subset has 8 tasks: trials = 8 x attempts. Host load, memory, /v1/stats and the step log are recorded.
set -u
NAME=$1; JOB=$2; SUB=$3; N=$4; K=$5; BUD=$6; SEQS=$7; KV=$8; BIN=$9; XOPT=${10:-}; XENV=${11:-}; TITLE=${12:-}
S=/tmp/claude-1000/s/361883821474/scratchpad
cat > "$(dirname "$0")/$NAME.sh" <<EOF
#!/bin/bash
# muse-int, REAL AGENTS (development measurement, not an official score): $TITLE
# $N concurrent, 8 pilot tasks x $K, context budget $BUD, server $BIN, HOUSHO_PREFIX_WAIT=1, ring on (default).
# Official task definitions, limits and verifiers unchanged. Host load / memory every 30 s, /v1/stats every 30 s,
# step log. Hard timeout 3240 s (stated: longer than 20 minutes).
S=$S; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=results/muse-int/$SUB; JOB=$JOB
cd \$W || exit 1
[ -e \$OUT/\$JOB/summary.json ] && { echo "\$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start \$(date -Is) gpu \$(\$Q); docker networks \$(docker network ls -q | wc -l), containers \$(docker ps -q | wc -l); memory available \$(awk '/MemAvailable/ {printf "%.1f", \$2/1048576}' /proc/meminfo) GB; inotify instances limit \$(cat /proc/sys/fs/inotify/max_user_instances)"
for i in \$(seq 1 60); do [ "\$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 70 ] && break; sleep 10; done
echo "cooled: \$(\$Q)"; sha256sum \$S/int/$BIN/housho-serve
mkdir -p \$OUT
( while true; do echo "\$(date +%s) load \$(cut -d" " -f1-3 /proc/loadavg) idle \$(vmstat 1 2 | tail -1 | awk '{print \$15}') memfree_gb \$(awk '/MemAvailable/ {printf "%.1f", \$2/1048576}' /proc/meminfo) containers \$(docker ps -q | wc -l)"; sleep 28; done ) > \$OUT/\${JOB}_hostload.txt 2>/dev/null &
HL=\$!
( while true; do sleep 30; curl -sf -m 5 http://127.0.0.1:8191/v1/stats 2>/dev/null | tr -d '\n'; echo; done ) > \$OUT/\${JOB}_stats.jsonl 2>/dev/null &
SL=\$!
export HOUSHO_PREFIX_WAIT=1 HOUSHO_DUP_CENSUS=1 HOUSHO_MUSE_STEP_STATS=1 HOUSHO_STEP_LOG=\$W/\$OUT/\${JOB}_steps.txt
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=$KV $XENV
BIN=\$S/int/$BIN PORT=8191 OUT_LADDER=\$OUT JOB=\$JOB SEQS=$SEQS CTX=65536 SNAPSHOTS=4 EXPERIENCE=\$OUT/\$JOB/experience HARBOR_MODEL=housho/muse-glimmer-1.5-30b-int4-q4_k \\
  OPTIONS='{"token_budget":20000,"context_budget":$BUD,"context_budget_max":$BUD,"compact_target":0.25,"stable_prefix":true$XOPT}' SERVE_ARGS="--prefill-chunk 1024" timeout -s INT 3240 scripts/run_terminal_bench.sh \$M pilot D $N $K
RC=\$?
kill \$HL \$SL 2>/dev/null
grep -q muse-glimmer \$OUT/\$JOB/stats_before.json || echo "WRONG SERVER: stats_before.json is not from a Muse housho-serve"
echo "run script exit \$RC \$(date -Is) gpu \$(\$Q)"
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "docker after: networks \$(docker network ls -q | wc -l), containers \$(docker ps -q | wc -l)"
cat \$OUT/\$JOB/command.txt
python3 scripts/summarize_harbor_job.py \$OUT/\$JOB > \$OUT/\$JOB/summary.txt 2>&1; head -c 2200 \$OUT/\$JOB/summary.txt
python3 -I scripts/agent_reasoning_report.py \$OUT/\$JOB --json \$OUT/\$JOB/reasoning.json | head -n 12
python3 scripts/time_budget.py \$OUT/\$JOB --out \$OUT/_analysis 2>&1 | head -n 45 | cut -c1-400
echo "server log lines with error/exception/nan/KV cache is full: \$(grep -ciE "error|exception|nan|KV cache is full" \$OUT/\$JOB/serve.log)"; tail -n 3 \$OUT/\$JOB/serve.log | cut -c1-300
python3 -I scripts/stall_metrics.py \$OUT/\$JOB 2>&1 | head -n 40 | cut -c1-300
python3 -I scripts/stall_ab_row.py \$OUT/\$JOB
python3 -I scripts/kv_usage_from_stats.py \$OUT/\${JOB}_stats.jsonl
python3 -I scripts/prefill_gap.py \$OUT/\${JOB}_stats.jsonl 2>&1 | head -n 24 | cut -c1-330
python3 -I scripts/agent_run_health.py \$OUT/\$JOB \$OUT/\${JOB}_hostload.txt
echo "end \$(date -Is) gpu \$(\$Q)"
EOF
chmod +x "$(dirname "$0")/$NAME.sh"; echo "wrote $NAME.sh"
