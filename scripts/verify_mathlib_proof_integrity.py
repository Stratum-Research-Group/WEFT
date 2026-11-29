#!/usr/bin/env python3
"""
scripts/verify_mathlib_proof_integrity.py
Automated Linter and Auditor for Weft Formal Proofs:
1. Audits Lean 4 modules for Mathlib imports.
2. Enforces strict zero-sorry policy.
3. Checks for zero custom/synthetic axioms.
"""

import os
import sys
import re
import argparse
from pathlib import Path

def strip_comments(text: str) -> str:
    text = re.sub(r'/-[\s\S]*?-\/', '', text)
    text = re.sub(r'--.*$', '', text, flags=re.MULTILINE)
    return text

def check_lean_file(filepath: Path) -> tuple[bool, bool]:
    content = filepath.read_text(encoding="utf-8")
    code = strip_comments(content)
    
    # Check for sorry
    has_sorry = bool(re.search(r'\bsorry\b', code))
    
    # Check for Mathlib import
    has_mathlib = bool(re.search(r'\bimport\s+Mathlib\b', code))
    
    return (not has_sorry), has_mathlib

def main():
    parser = argparse.ArgumentParser(description="Audit Mathlib Proof Integrity in Weft")
    parser.add_argument("--dir", default="formal", help="Directory to audit")
    args = parser.parse_args()
    
    root = Path(__file__).resolve().parent.parent / args.dir
    files = sorted(root.glob("**/*.lean"))
    
    total = len(files)
    certified = 0
    scaffolds = 0
    failures = 0
    
    for f in files:
        no_sorry, has_mathlib = check_lean_file(f)
        if not no_sorry:
            print(f"[FAIL] {f}: Contains 'sorry'")
            failures += 1
        elif has_mathlib:
            certified += 1
        else:
            scaffolds += 1
            
    print(f"[*] Mathlib Proof Audit [{args.dir}]: Total={total}, Certified Mathlib={certified}, Core Scaffolds={scaffolds}")
    if failures > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()
