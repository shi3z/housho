#!/bin/bash
# Generates the GPU slot that runs the "Parallel Research" page of housho-serve against the real model: the fixture
# corpus, 4 research workers with a given plan, headless screenshots while the agents work and at the end.
#   gen_ui_slot.sh <queue dir> <slot name> [server port] [corpus base port]
D=${1:?queue dir}; NAME=${2:?name}; PORT=${3:-8197}; CP=${4:-18430}
cat > "$D/$NAME.sh" <<EOS
#!/bin/bash
# parallel-research lane 7: the UI against the real engine (one session, 4 workers; not a benchmark cell)
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-research
BIN=\${BIN:-\$S/research/bin/housho-serve.v2}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
OUT=\$S/research/raw/$NAME; mkdir -p \$OUT/shots \$OUT/tmp
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
echo "start \$(date -Is) gpu \$(\$Q)"
for i in \$(seq \${COOL_TRIES:-24}); do t=\$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "\$t" -le 68 ] && break; sleep 10; done; echo "cooled: \$(\$Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48
( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 2; done ) > \$OUT/gpu.csv &
TP=\$!
RESEARCH_TEST_TMP=\$OUT/tmp SERVE_BIN=\$BIN AGENTS=4 KEEP_STATE=\$OUT/final_state.json timeout \${TMO:-600} \$W/scripts/research_ui_test.sh \$M build $PORT $CP \$OUT/shots 2>&1 | cut -c1-1500
echo "exit \${PIPESTATUS[0]} \$(date -Is) gpu \$(\$Q)"
kill \$TP 2>/dev/null
echo "end \$(date -Is) gpu \$(\$Q)"
EOS
chmod +x "$D/$NAME.sh"; echo "$D/$NAME.sh"
