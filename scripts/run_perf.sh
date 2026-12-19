#!/usr/bin/env bash
# Performance and correctness measurements on one GPU, in the order the report uses them.
# Every throughput run starts from a card cooled to $COOL degrees and logs temperature, clocks, power, throttle
# reasons, memory and tok/s every 200 ms. Nothing here changes a thermal limit or a safety setting of the card.
#
#   scripts/run_perf.sh <model.gguf> [tag]        tag names the result files (default: the date)
set -u
MODEL=${1:?model path}
TAG=${2:-$(date +%Y%m%d)}
BIN=${BIN:-build-hb}
COOL=${COOL:-60}
AGENTS=${AGENTS:-1,2,4,8,16,24,32,48,64}
BIG=${BIG:-96,128}
export HOUSHO_MMQ_ID_J=${HOUSHO_MMQ_ID_J:-8}
R=results/$TAG
mkdir -p "$R"
cool() { while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "$COOL" ]; do sleep 5; done; }

echo "== correctness: regression suite" | tee "$R/log.txt"
$BIN/test_correctness "$MODEL" 0 > "$R/test_correctness.txt" 2>&1; echo "exit $?" | tee -a "$R/log.txt"
echo "== correctness matrix, deterministic then batched" | tee -a "$R/log.txt"
$BIN/correctness_matrix --model "$MODEL" --mode deterministic --out "$R/correctness.jsonl" > "$R/correctness_deterministic.txt" 2>&1; echo "exit $?" | tee -a "$R/log.txt"
$BIN/correctness_matrix --model "$MODEL" --mode batched --out "$R/correctness.jsonl" > "$R/correctness_batched.txt" 2>&1; echo "exit $?" | tee -a "$R/log.txt"

echo "== VRAM accounting" | tee -a "$R/log.txt"
$BIN/bench_vram --model "$MODEL" --agents 1,2,4,8,16,24,32,48,64,96,128 --cells 1024,4096 --out "$R/vram.jsonl" > "$R/vram.txt" 2>&1; echo "exit $?" | tee -a "$R/log.txt"

echo "== scaling from a cooled card (each agent count starts at <= $COOL C)" | tee -a "$R/log.txt"
cool
$BIN/bench_scaling --model "$MODEL" --unified 0 --share fork --agents "$AGENTS" --gen 128 --cool "$COOL" \
    --out "$R/scaling_cold.jsonl" --log "$R/telemetry_scaling_cold.csv" > /dev/null 2> "$R/scaling_cold.err"
# the largest counts need their own, smaller contexts to fit beside the model
for n in ${BIG//,/ }; do
    cool
    $BIN/bench_scaling --model "$MODEL" --unified 0 --share fork --agents "$n" --gen 128 --prefix 512 --cool "$COOL" \
        --out "$R/scaling_cold.jsonl" --log "$R/telemetry_scaling_cold_$n.csv" > /dev/null 2> "$R/scaling_cold_$n.err" || echo "$n agents: did not run" | tee -a "$R/log.txt"
done

echo "== sustained load, 5 minutes per agent count, cooled start" | tee -a "$R/log.txt"
for n in ${SUSTAIN:-32 64}; do
    cool
    $BIN/bench_scaling --model "$MODEL" --unified 0 --share fork --agents "$n" --gen 256 --sustain 330 \
        --out "$R/sustained.jsonl" --log "$R/telemetry_sustained_$n.csv" > /dev/null 2> "$R/sustained_$n.err"
done
echo "== done" | tee -a "$R/log.txt"
