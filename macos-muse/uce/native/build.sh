#!/bin/sh
# Housho の記憶検索 (無改変) を Mac で共有ライブラリにする
set -eu
here=$(cd "$(dirname "$0")" && pwd); repo=$here/../../..; out=$here/../target; mkdir -p "$out"
sed -n '/^static std::vector<std::string> predictor_keys/,/^\/\/ runtime$/p' "$repo/src/agent/agent.cpp" | sed '$d' | sed '/^\/\/ ---/d' > "$out/predictor.inc"
grep -q 'AddressPredictor::predict' "$out/predictor.inc"
c++ -std=c++17 -O2 -shared -fPIC -I "$repo/include" -I "$out" "$repo/src/memory/memory.cpp" "$here/shim.cpp" -o "$out/libhmem.dylib"
