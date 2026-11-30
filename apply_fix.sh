#!/usr/bin/env bash
# Applies the serve_any dense-tensor fix. Fails loudly if nothing changes.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f weft/serve_any.py ] || [ ! -f weft/format.py ]; then
  echo "ERROR: run this from the WEFT repo root (weft/serve_any.py not found)." >&2
  exit 1
fi

SENTINEL="def get_dense"
TEST_FILE="tests/test_serve_any_dense.py"

if grep -q "$SENTINEL" weft/serve_any.py && [ -f "$TEST_FILE" ]; then
  echo "Already applied: $SENTINEL present in weft/serve_any.py and $TEST_FILE exists."
else
  if ! git apply --check serve_any_dense.patch 2>/tmp/serve_any_patch_err.txt; then
    echo "ERROR: patch does not apply cleanly to this tree:" >&2
    cat /tmp/serve_any_patch_err.txt >&2
    echo "Expected base: GitHub master 5cfded7. If your tree differs, send the error back." >&2
    exit 1
  fi
  git apply serve_any_dense.patch
fi

# Verification: the edit must actually be present.
if ! grep -q "$SENTINEL" weft/serve_any.py; then
  echo "ERROR: weft/serve_any.py does not contain '$SENTINEL' after applying. Nothing changed." >&2
  exit 1
fi
if [ ! -f "$TEST_FILE" ]; then
  echo "ERROR: $TEST_FILE missing after applying." >&2
  exit 1
fi
if ! grep -q 'get_dense("model.embed_tokens.weight")' weft/serve_any.py; then
  echo "ERROR: dense embedding lookup not found in weft/serve_any.py." >&2
  exit 1
fi

echo "Patch verified: serve_any.py reads container.dense and $TEST_FILE is in place."
git diff --stat || true

if python3 -c "import torch, transformers, pytest" 2>/dev/null; then
  echo "Running tests/test_serve_any_dense.py ..."
  python3 -m pytest "$TEST_FILE" -q
else
  echo "WARNING: torch/transformers/pytest not installed; skipping test run." >&2
  echo "Install with: pip install torch transformers pytest   then run:" >&2
  echo "  python3 -m pytest tests/test_serve_any_dense.py -q" >&2
fi
