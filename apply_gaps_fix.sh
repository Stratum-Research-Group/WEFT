#!/usr/bin/env bash
# Closes serve_any.py gaps: causal mask, RoPE, config-driven eps/heads/theta, Gemma (1+w).
# Apply AFTER weft-serve-any-fix.zip (dense fix). Fails loudly if nothing changed. Never pushes.
set -euo pipefail
cd "$(dirname "$0")"
[ -f weft/serve_any.py ] || { echo "ERROR: run from the WEFT repo root." >&2; exit 1; }
grep -q "def get_dense" weft/serve_any.py || { echo "ERROR: dense fix not applied yet. Run apply_fix.sh from weft-serve-any-fix.zip first." >&2; exit 1; }
if grep -q "def _arch" weft/serve_any.py && [ -f tests/test_serve_any_vs_hf.py ]; then
  echo "Already applied."
else
  git apply --check serve_any_gaps.patch 2>/tmp/gaps_err.txt || { echo "ERROR: patch does not apply:" >&2; cat /tmp/gaps_err.txt >&2; exit 1; }
  git apply serve_any_gaps.patch
fi
grep -q "def _arch" weft/serve_any.py || { echo "ERROR: edit missing, nothing changed." >&2; exit 1; }
grep -q "masked_fill" weft/serve_any.py || { echo "ERROR: causal mask missing." >&2; exit 1; }
[ -f tests/test_serve_any_vs_hf.py ] || { echo "ERROR: test file missing." >&2; exit 1; }
echo "Patch verified."
git diff --stat
echo
echo "Now run:  python3 -m pytest tests/test_serve_any_vs_hf.py tests/test_serve_any_dense.py -q -s"
echo "PASS = 10 passed, and the two [llama]/[gemma] lines show max|dlogit| < 1e-3 and top-token agreement=100%."
