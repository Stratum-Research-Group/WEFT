#!/usr/bin/env bash
# Applies o11a_converter_fix.patch in the WEFT repo root. Fails loudly. Never pushes.
set -euo pipefail
die() { echo "FAIL: $*" >&2; exit 1; }
[ -d .git ] && [ -f weft/serve_any.py ] || die "run from the WEFT repo root (needs .git and weft/serve_any.py)"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$here/o11a_converter_fix.patch"
[ -f "$P" ] || die "patch file missing next to this script"
grep -q "def generate_ids" weft/serve_worker.py 2>/dev/null && grep -q "def collect_state_dict" weft/converter.py \
  && { echo "already applied, nothing to do"; exit 0; }
grep -q "def _arch" weft/serve_any.py || die "serve_any gaps fix not present: apply weft-serve-any-gaps-fix first (master b71989a has it)"
before="$(git status --porcelain | md5sum)"
git apply --check "$P" || die "patch does not apply cleanly (base should be master b71989a)"
git apply "$P" || die "git apply failed"
after="$(git status --porcelain | md5sum)"
[ "$before" != "$after" ] || die "nothing changed after applying"
grep -q "def collect_state_dict" weft/converter.py || die "verify: collect_state_dict missing"
grep -q "def generate_ids" weft/serve_worker.py || die "verify: serve_worker missing"
grep -q "WEFT_PY_WORKER" csrc/cli/weft_server.cpp || die "verify: server proxy missing"
grep -q "collect_state_dict" scripts/convert_full_gemma4_e4b.py || die "verify: e4b script not patched"
echo "OK. Next:  python3 -m pytest tests/test_serve_worker.py tests/test_serve_any_dense.py tests/test_serve_any_vs_hf.py -q -s"
