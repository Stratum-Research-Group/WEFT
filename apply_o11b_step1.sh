#!/usr/bin/env bash
# Applies o11b_step1.patch (C++ layer loop + dump harness) in the WEFT repo root. Fails loudly. Never pushes.
set -euo pipefail
die() { echo "FAIL: $*" >&2; exit 1; }
[ -d .git ] && [ -f weft/serve_any.py ] || die "run from the WEFT repo root"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$here/o11b_step1.patch"
[ -f "$P" ] || die "patch file missing next to this script"
[ -f csrc/cli/weft_layer_forward.h ] && { echo "already applied, nothing to do"; exit 0; }
grep -q "def generate_ids" weft/serve_worker.py 2>/dev/null || die "O11a not present (base should be master e0dca27 or later)"
command -v g++ >/dev/null || die "g++ not found"
git apply --check "$P" || die "patch does not apply cleanly (base should be master e0dca27)"
git apply "$P" || die "git apply failed"
for f in csrc/cli/weft_layer_forward.h csrc/cli/weft_layer_dump.cpp scripts/export_layer_bundle.py tests/test_layer_forward_cpp.py docs/O11B_CPP_PLAN.md; do
  [ -f "$f" ] || die "verify: $f missing"; done
grep -q "trace" weft/serve_any.py || die "verify: serve_any trace hook missing"
mkdir -p build
g++ -O3 -march=native -std=c++17 csrc/cli/weft_layer_dump.cpp -o build/weft_layer_dump || die "C++ build failed"
echo "OK, built build/weft_layer_dump. Next:"
echo "  python3 -m pytest tests/test_layer_forward_cpp.py tests/test_serve_any_vs_hf.py tests/test_serve_any_dense.py tests/test_serve_worker.py -q -s"
echo "  then on a real model:  python3 scripts/export_layer_bundle.py MODEL.weft --ids 1,2,3,4,5 --max-layers 2 --out m.wlb && build/weft_layer_dump m.wlb --time 20"
