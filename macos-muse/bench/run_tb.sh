#!/bin/sh
# Terminal-Bench 2.1 を museagent で実行する。使い方: ./run_tb.sh ジョブ名 タスク名...
set -eu
cd "$(dirname "$0")"
[ -d .venv ] || { uv venv -q --python 3.12 .venv && VIRTUAL_ENV="$PWD/.venv" uv pip install -q harbor==0.30.0; }
[ -d data ] || .venv/bin/harbor download terminal-bench/terminal-bench-2-1 -o data
job=$1; shift
include=""
for task in "$@"; do include="$include -i $task"; done
PYTHONPATH="$PWD" exec .venv/bin/harbor run -p data/terminal-bench-2-1 $include \
  --agent-import-path harbor_agent:MuseAgent --n-concurrent 1 --job-name "$job" -o results/jobs -y
