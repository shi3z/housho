#!/bin/sh
# Terminal-Bench 2.1 の全89問を、この Mac 1台 (Docker。amd64 イメージは Rosetta で動く) で実行する。使い方: ./run_full.sh <medium|xhigh> <ジョブ名>
# effort ごとに別ジョブ (別実験)。制限時間と verifier は公式のまま、再試行なし、同時実行1。
# 中断した場合は同じ引数で実行すると、終わっていないタスクから再開する。
set -eu
cd "$(dirname "$0")"
effort=$1; job=$2
case $effort in medium|xhigh) ;; *) echo "effort は medium か xhigh" >&2; exit 2 ;; esac
[ -d .venv ] || { uv venv -q --python 3.12 .venv && VIRTUAL_ENV="$PWD/.venv" uv pip install -q harbor==0.30.0; }
[ -d data ] || .venv/bin/harbor download terminal-bench/terminal-bench-2-1 -o data
export MUSEAGENT_EFFORT="$effort" PYTHONPATH="$PWD"
dir="results/jobs/$job"
if [ -f "$dir/config.json" ]; then
  [ "$(cat "results/$job.effort")" = "$effort" ] || { echo "ジョブ $job の effort が違う" >&2; exit 2; }
  set -- job resume -p "$dir"
else
  mkdir -p results/jobs; echo "$effort" > "results/$job.effort"
  set -- run -p data/terminal-bench-2-1 --agent-import-path harbor_agent:MuseAgent \
    --n-concurrent 1 --job-name "$job" -o results/jobs -y
fi
python3 image_gc.py "$dir" >> "results/$job.gc.log" 2>&1 &
caffeinate -is .venv/bin/harbor "$@" </dev/null
