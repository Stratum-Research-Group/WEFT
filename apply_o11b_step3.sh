#!/usr/bin/env bash
# Applies o11b_step3.patch (weft-server native generation, WEFT_NATIVE=1). Fails loudly. Never pushes.
set -euo pipefail
die() { echo "FAIL: $*" >&2; exit 1; }
[ -d .git ] && [ -f weft/serve_any.py ] || die "run from the WEFT repo root"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$here/o11b_step3.patch"
[ -f "$P" ] || die "patch file missing next to this script"
[ -f csrc/cli/weft_native_engine.h ] && { echo "already applied, nothing to do"; exit 0; }
[ -f csrc/cli/weft_container.h ] || die "step 2 not applied: apply weft-o11b-step1.zip then weft-o11b-step2.zip first"
git apply --check "$P" || die "patch does not apply cleanly (base: e0dca27 + steps 1 and 2)"
git apply "$P" || die "git apply failed"
grep -q "WEFT_NATIVE" csrc/cli/weft_server.cpp || die "verify: server hook missing"
bash scripts/check_build.sh || die "weft-server does not compile"
mkdir -p build
g++ -std=c++20 -O3 -march=native -fopenmp -pthread -I. -Icsrc/include -Icsrc/cli -Icsrc/loader csrc/cli/weft_server.cpp -o build/weft-server || die "server build failed"
echo "OK, built build/weft-server. Next:"
echo "  python3 -m pytest tests/test_native_server_o11b.py -q -s      (expect 3 passed)"
echo "  real model:  WEFT_NATIVE=1 ./build/weft-server MODEL.weft 8091 &"
echo "  curl -s localhost:8091/v1/completions -d '{\"prompt_ids\":[1,2,3,4],\"max_tokens\":8,\"ignore_eos\":true}'"
