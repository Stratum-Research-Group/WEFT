#!/usr/bin/env bash
# Run from the WEFT repo root. Fails loudly if lakefile.lean did not change.
set -euo pipefail
[ -f lakefile.lean ] && [ -d formal ] || { echo "FAIL: run from the WEFT repo root (needs lakefile.lean and formal/)"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
before=$(sha256sum lakefile.lean | cut -d' ' -f1)
python3 "$HERE/register_roots.py"
after=$(sha256sum lakefile.lean | cut -d' ' -f1)
roots=$(grep -o '`«[^»]*»' lakefile.lean | sort -u | wc -l)
files=$(ls formal/*.lean | wc -l)
if [ "$before" = "$after" ]; then
  if [ "$roots" -eq "$files" ]; then echo "OK: already registered ($roots roots = $files files), nothing to change"; exit 0; fi
  echo "FAIL: lakefile.lean unchanged but roots ($roots) != files ($files)"; exit 1
fi
[ "$roots" -eq "$files" ] || { echo "FAIL: after edit roots ($roots) != files ($files)"; exit 1; }
git diff --quiet -- lakefile.lean && { echo "FAIL: git sees no change in lakefile.lean"; exit 1; }
git diff --stat -- lakefile.lean
echo "OK: lakefile.lean changed, $roots roots = $files files. Now commit and push."
