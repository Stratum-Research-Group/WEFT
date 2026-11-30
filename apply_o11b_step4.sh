#!/usr/bin/env bash
# Applies o11b_step4.patch (C++ tokenizer + chat templates + NFC + server text I/O). Fails loudly. Never pushes.
set -euo pipefail
die() { echo "FAIL: $*" >&2; exit 1; }
[ -d .git ] && [ -f weft/serve_any.py ] || die "run from the WEFT repo root"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$here/o11b_step4.patch"
[ -f "$P" ] || die "patch file missing next to this script"
[ -f csrc/cli/weft_tokenizer.h ] && { echo "already applied, nothing to do"; exit 0; }
[ -f csrc/cli/weft_native_engine.h ] || die "step 3 not applied (csrc/cli/weft_native_engine.h missing)"
git apply --check "$P" || die "patch does not apply cleanly (base: master b9ea335)"
git apply "$P" || die "git apply failed"
bash scripts/check_build.sh || die "weft-server does not compile"
mkdir -p build
g++ -O2 -std=c++17 csrc/cli/weft_tok_cli.cpp -o build/weft_tok || die "weft_tok build failed"
g++ -std=c++20 -O3 -march=native -fopenmp -pthread -I. -Icsrc/include -Icsrc/cli -Icsrc/loader csrc/cli/weft_server.cpp -o build/weft-server || die "server build failed"
echo "OK, built build/weft_tok and build/weft-server. Next:"
echo "  pip install tokenizers transformers   (if missing)"
echo "  python3 -m pytest tests/test_tokenizer_cpp.py tests/test_native_server_o11b.py -q -s     (expect 10 passed; the real-tokenizer test downloads Qwen2.5's tokenizer, or skips offline)"
echo "  your model's tokenizer:  python3 scripts/check_tokenizer_parity.py /path/to/tokenizer_dir      (expect RESULT: PASS)"
echo "  serve text:  WEFT_NATIVE=1 WEFT_TOKENIZER=/path/to/tokenizer_dir ./build/weft-server MODEL.weft 8091 &"
echo "  curl -s localhost:8091/v1/chat/completions -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":16}'"
