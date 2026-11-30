#!/usr/bin/env bash
# Fails if the native server does not compile. Run from the repo root.
# Added after a commit reached master with a broken csrc/cli/weft_server.cpp.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${TMPDIR:-/tmp}/weft_server_check_build"
echo "[BUILD] g++ -std=c++20 csrc/cli/weft_server.cpp"
g++ -std=c++20 -O1 -march=native -fopenmp -pthread \
    -I. -Icsrc/include -Icsrc/cli -Icsrc/loader \
    csrc/cli/weft_server.cpp -o "$OUT"
echo "[PASS] weft_server compiles."
