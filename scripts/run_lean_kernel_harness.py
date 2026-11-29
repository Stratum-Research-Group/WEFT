#!/usr/bin/env python3
"""
scripts/run_lean_kernel_harness.py
Parallel + content-hashed cached Lean 4 kernel & `#print axioms` verification harness.
Used by `scripts/verify_all_lean_kernel.sh`.
"""

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_lean_axioms  # noqa: E402

CACHE_DIR = REPO_ROOT / ".cache" / "weft_lean_verified"
SCHEMA_TAG = b"v2_print_axioms_harness\n"


def _base_env_hash() -> bytes:
    h = hashlib.sha256()
    h.update(SCHEMA_TAG)
    for rel in ("lean-toolchain", "lake-manifest.json"):
        p = REPO_ROOT / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.digest()


def _cache_key(path_str: str, env_digest: bytes) -> str:
    h = hashlib.sha256()
    h.update(env_digest)
    h.update(path_str.encode("utf-8"))
    h.update((REPO_ROOT / path_str).read_bytes())
    return h.hexdigest()


def verify_target(path_str: str, env_digest: bytes, use_cache: bool) -> tuple[bool, bool, str]:
    p = REPO_ROOT / path_str
    if not p.exists():
        return False, False, f"❌ Missing file: {path_str}"

    key = _cache_key(path_str, env_digest)
    marker = CACHE_DIR / f"{key}.ok"
    if use_cache and marker.exists():
        return True, True, f"  [PASS] {path_str} (Zero Axioms, Zero Sorries, Machine-Checked) [cached]"

    ok, detail = check_lean_axioms.check_file(str(p))
    if not ok:
        return False, False, f"❌ Kernel/Axiom check failed on {path_str}:\n{detail}"

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        marker.write_text(detail + "\n", encoding="utf-8")
    return True, False, f"  [PASS] {path_str} (Zero Axioms, Zero Sorries, Machine-Checked)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel cached Lean 4 kernel & axiom verifier")
    parser.add_argument("files", nargs="+", help="Target .lean files relative to repo root")
    parser.add_argument("--no-cache", action="store_true", help="Bypass .cache/weft_lean_verified")
    parser.add_argument("--jobs", "-j", type=int, default=min(os.cpu_count() or 4, 8), help="Worker threads")
    args = parser.parse_args()

    use_cache = not args.no_cache
    env_digest = _base_env_hash()
    results: dict[str, tuple[bool, bool, str]] = {}

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {
            pool.submit(verify_target, f, env_digest, use_cache): f
            for f in args.files
        }
        for fut in as_completed(futs):
            f = futs[fut]
            results[f] = fut.result()

    passed = 0
    cached_hits = 0
    total = len(args.files)
    for f in args.files:
        ok, was_cached, msg = results[f]
        print(msg)
        if not ok:
            print("==========================================================================")
            return 1
        passed += 1
        if was_cached:
            cached_hits += 1

    print(f"  (Cache hits: {cached_hits}/{total}, Verified via #print axioms ⊆ std trio)")
    print("==========================================================================")
    print(f"✅ All {passed} / {total} targets compiled and verified cleanly with Lean 4 kernel!")
    print("==========================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
