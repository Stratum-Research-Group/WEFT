#!/usr/bin/env python3
"""
scripts/auto_upgrade_weft_mathlib.py
Safe Guarded Worker for WEFT Lean 4 Formal Proof Auditing & Upgrade:
- Dynamically protects every `.lean` stem referenced anywhere in `tests/`,
  `weft/`, `weft_suite/`, `scripts/*.sh`, or `Makefile`, plus any file
  marked `WEFT:PROTECTED`.
- Defaults strictly to `--dry-run` (read-only audit). Never mutates files
  or creates git commits unless `--execute` is explicitly provided.
"""

import argparse
import glob
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FORMAL_DIR = REPO_ROOT / "formal"


def collect_referenced_stems() -> set[str]:
    """Return every formal/**/*.lean stem referenced in tests, Python code, scripts, or Makefile."""
    stems = {p.stem for p in FORMAL_DIR.glob("**/*.lean")}
    scan_paths = (
        sorted(glob.glob(str(REPO_ROOT / "tests" / "**" / "*.py"), recursive=True))
        + sorted(glob.glob(str(REPO_ROOT / "weft" / "**" / "*.py"), recursive=True))
        + sorted(glob.glob(str(REPO_ROOT / "weft_suite" / "**" / "*.py"), recursive=True))
        + sorted(glob.glob(str(REPO_ROOT / "scripts" / "*.sh")))
        + [str(REPO_ROOT / "Makefile")]
    )
    referenced: set[str] = set()
    for sp in scan_paths:
        p = Path(sp)
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for s in stems:
            if s in txt:
                referenced.add(s)
    return referenced


def run_cmd(cmd, cwd=REPO_ROOT):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def verify_file(filepath: Path) -> bool:
    rel_path = filepath.relative_to(REPO_ROOT)
    res = run_cmd(["lake", "env", "lean", str(rel_path)])
    return res.returncode == 0


def classify_module(filepath: Path, referenced_stems: set[str]) -> str:
    content = filepath.read_text(encoding="utf-8", errors="ignore")
    if "WEFT:PROTECTED" in content or filepath.stem in referenced_stems:
        return "protected"
    if "Stratum.Universal." in content and "dissipation_density_nonneg" in content:
        return "generic_template"
    if "import Mathlib" in content:
        return "genuine_mathlib"
    return "pure_core"


def main():
    parser = argparse.ArgumentParser(
        description="Guarded audit/upgrade tool for WEFT Lean 4 formal modules."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly allow modifying unprotected, unreferenced modules (default: dry-run).",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("  WEFT MATHLIB UPGRADE & PROTECTION AUDITOR")
    print("=" * 80)

    referenced_stems = collect_referenced_stems()
    files = sorted(FORMAL_DIR.glob("**/*.lean"))

    counts = {"protected": 0, "genuine_mathlib": 0, "pure_core": 0, "generic_template": 0}
    candidates = []
    for f in files:
        kind = classify_module(f, referenced_stems)
        counts[kind] += 1
        if kind == "pure_core":
            candidates.append(f)

    print(f"Total modules:              {len(files)}")
    print(f"Protected / test-referenced:{counts['protected']}")
    print(f"Genuine Mathlib modules:    {counts['genuine_mathlib']}")
    print(f"Generic template modules:   {counts['generic_template']}")
    print(f"Unprotected pure-core:      {counts['pure_core']}")

    if not args.execute:
        print("\n[DRY-RUN] No files modified and no git commits created.")
        print("[DRY-RUN] Rewriting unprotected modules requires topic-specific proofs rather than boilerplate templates.")
        return

    if not candidates:
        print("\n[OK] Zero unprotected pure-core modules require migration.")
        return

    print("\n[BLOCKED] Refusing to overwrite modules with generic templates automatically.")
    print("Unprotected pure-core candidates:")
    for c in candidates:
        print(f"  - {c.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
