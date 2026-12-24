#!/bin/bash
# The server's HTTP paths for Muse Glimmer on the CPU: housho-serve-mock (the server on the scripted engine, with the
# model file's tokenizer and chat format) answers from tests/data/serve_mock_replies.json, and
# scripts/muse_serve_check.py runs its checks against it. No GPU. What this proves is the plumbing (rendering, stream
# parsing, sessions, fork, cancel, the agent runtime's tool loop); the model's behaviour is not involved.
#   scripts/serve_mock_test.sh <muse model.gguf> [build dir] [port]
set -u
M=$1; B=${2:-build}; PORT=${3:-8190}
W=$(cd "$(dirname "$0")/.." && pwd)
O=$(mktemp -d -p "${SERVE_TEST_TMP:-${TMPDIR:-/tmp}}")
HOUSHO_CHAT_DATE=2026-12-24 HOUSHO_MOCK_REPLIES=$W/tests/data/serve_mock_replies.json HOUSHO_MOCK_STEP_MS=${STEP_MS:-4} \
  "$W/$B/housho-serve-mock" --model "$M" --seqs 8 --ctx-per-seq 8192 --snapshots 2 --port $PORT --data "$O/data" > "$O/server.log" 2>&1 &
PID=$!
for i in $(seq 1 100); do curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 0.3; done
python3 -I "$W/scripts/muse_serve_check.py" --server http://127.0.0.1:$PORT --out "$O" "${@:4}"
RC=$?
kill $PID; wait $PID 2>/dev/null
[ $RC != 0 ] && { echo "--- server log"; tail -n 20 "$O/server.log"; }
echo "output in $O"
exit $RC
