#!/usr/bin/env bash
# Applies o11b_step2.patch (C++ .weft reader + SubbitLinear). Fails loudly. Never pushes.
set -euo pipefail
die() { echo "FAIL: $*" >&2; exit 1; }
[ -d .git ] && [ -f weft/serve_any.py ] || die "run from the WEFT repo root"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$here/o11b_step2.patch"
[ -f "$P" ] || die "patch file missing next to this script"
[ -f csrc/cli/weft_container.h ] && { echo "already applied, nothing to do"; exit 0; }
[ -f csrc/cli/weft_layer_forward.h ] || die "step 1 not applied: run apply_o11b_step1.sh first (weft-o11b-step1.zip)"
command -v g++ >/dev/null || die "g++ not found"
git apply --check "$P" || die "patch does not apply cleanly (base: master e0dca27 + step 1)"
git apply "$P" || die "git apply failed"
for f in csrc/cli/weft_container.h csrc/cli/weft_model_loader.h; do [ -f "$f" ] || die "verify: $f missing"; done
mkdir -p build
g++ -O3 -march=native -std=c++17 csrc/cli/weft_layer_dump.cpp -o build/weft_layer_dump || die "C++ build failed"
echo "OK, rebuilt build/weft_layer_dump. Next:"
echo "  python3 -m pytest tests/test_layer_forward_cpp.py -q -s      (expect 10 passed)"
echo "  real model: python3 scripts/export_layer_bundle.py MODEL.weft --ids 1,2,3,4,5 --max-layers 2 --no-weights --out e.wlb"
echo "              build/weft_layer_dump e.wlb --weft MODEL.weft --time 20"
