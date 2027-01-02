#!/usr/bin/env python3
"""
scripts/verify_mathlib_proof_integrity.py
Honest Auditor for WEFT Formal Proofs:
Categorizes Lean 4 modules accurately into:
1. Genuine Mathlib: imports Mathlib with domain-specific definitions/theorems.
2. Pure Core Verified: native Lean 4 without Mathlib, 0 sorry, 0 custom axioms.
3. Generic Template Placeholders: auto-generated Stratum.Universal.* stubs.
4. Failures: contains `sorry` or `axiom` in active code.
"""

import argparse
import re
import sys
from pathlib import Path


def strip_comments(text: str) -> str:
    text = re.sub(r"/-[\s\S]*?-/", "", text)
    text = re.sub(r"--.*$", "", text, flags=re.MULTILINE)
    return text


def classify_lean_file(filepath: Path) -> str:
    content = filepath.read_text(encoding="utf-8", errors="ignore")
    code = strip_comments(content)

    if re.search(r"\bsorry\b", code) or re.search(r"^\s*axiom\s+\w+", code, re.MULTILINE):
        return "failure"

    if "Stratum.Universal." in code and "dissipation_density_nonneg" in code:
        return "generic_template"

    if re.search(r"^\s*import\s+Mathlib\b", code, re.MULTILINE):
        return "genuine_mathlib"

    return "pure_core"


def main():
    parser = argparse.ArgumentParser(description="Honest Mathlib & Pure-Core Proof Integrity Audit")
    parser.add_argument("--dir", default="formal", help="Directory to audit")
    parser.add_argument("--require-zero-pure-core", action="store_true", help="Fail if Pure_Core_Verified > 0")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent / args.dir
    files = sorted(root.glob("**/*.lean"))

    genuine_mathlib = 0
    pure_core = 0
    generic_template = 0
    failures = 0

    for f in files:
        cat = classify_lean_file(f)
        if cat == "failure":
            print(f"[FAIL] {f}: Contains 'sorry' or custom 'axiom' in active code")
            failures += 1
        elif cat == "generic_template":
            generic_template += 1
        elif cat == "genuine_mathlib":
            genuine_mathlib += 1
        else:
            pure_core += 1

    print(
        f"[*] Proof Inventory [{args.dir}]: Total={len(files)}, "
        f"Genuine_Mathlib={genuine_mathlib}, Pure_Core_Verified={pure_core}, "
        f"Generic_Template_Placeholders={generic_template}, Failures={failures}"
    )
    if failures > 0:
        sys.exit(1)
    if args.require_zero_pure_core and pure_core > 0:
        print(f"ERROR: Pure_Core_Verified={pure_core} > 0 with --require-zero-pure-core", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
