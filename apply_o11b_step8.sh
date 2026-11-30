#!/usr/bin/env bash
# Applies o11b_step8.patch (more tests (q/k-norm, odd ranks) and Gemma3/4 refusal). Fails loudly. Never pushes.
set -euo pipefail
die() { echo "FAIL: $*" >&2; exit 1; }
[ -d .git ] && [ -f weft/serve_any.py ] || die "run from the WEFT repo root"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$here/o11b_step8.patch"
[ -f "$P" ] || die "patch file missing next to this script"
grep -q "WEFT_ALLOW_UNSUPPORTED" csrc/cli/weft_model_loader.h 2>/dev/null && { echo "already applied, nothing to do"; exit 0; }
grep -q "final_softcap" csrc/cli/weft_layer_forward.h || die "step 7 not applied (apply steps 5, 6, 7 first)"
git apply --check "$P" || die "patch does not apply cleanly (base: master edce60b + steps 5, 6, 7)"
git apply "$P" || die "git apply failed"
mkdir -p build
g++ -std=c++20 -O3 -march=native -fopenmp -pthread -I. -Icsrc/include -Icsrc/cli -Icsrc/loader csrc/cli/weft_server.cpp -o build/weft-server || die "server build failed"
echo "OK, built build/weft-server. Test:"
echo "  python3 -m pytest tests/test_qknorm_rank_o11b.py tests/test_gemma2_window_softcap_o11b.py tests/test_layer_forward_cpp.py tests/test_sampling_stream_o11b.py tests/test_native_server_o11b.py tests/test_tokenizer_cpp.py -q"
