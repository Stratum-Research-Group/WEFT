import os
import shutil
import pytest
pytestmark = pytest.mark.skipif(shutil.which("lean") is None and not os.path.exists(os.path.expanduser("~/.elan/bin/lean")), reason="Lean 4 compiler not installed")
"""
Unit tests for Lean 4 Verified LittleBit-2 Joint-ITQ Invariant Theorems.
"""

import subprocess
import pytest


def test_lean4_littlebit_theorems_kernel_verification():
    lean_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "formal", "LittleBitTheorems.lean")
    assert os.path.exists(lean_file), f"LittleBitTheorems.lean not found at {lean_file}"

    cmd = ["lake", "env", "lean", lean_file] if "import Mathlib" in open(lean_file, encoding="utf-8").read() else ["lean", lean_file]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Lean 4 kernel verification failed:\n{result.stderr}\n{result.stdout}"
    assert result.stdout.strip() == "", f"Lean 4 kernel emitted unexpected warnings/errors: {result.stdout}"
