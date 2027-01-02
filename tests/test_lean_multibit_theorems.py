import os
import shutil
import pytest
pytestmark = pytest.mark.skipif(shutil.which("lean") is None and not os.path.exists(os.path.expanduser("~/.elan/bin/lean")), reason="Lean 4 compiler not installed")
"""
Unit tests for Lean 4 Multi-Bit Continuum Invariant Theorems.
"""

import subprocess
import pytest


def test_lean4_multibit_theorems_kernel_verification():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    lean_file = os.path.join(repo_root, "formal", "MultiBitTheorems.lean")
    assert os.path.exists(lean_file), f"MultiBitTheorems.lean not found at {lean_file}"

    result = subprocess.run(
        ["lake", "env", "lean", lean_file],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Lean 4 kernel verification failed:\n{result.stderr}\n{result.stdout}"
    assert result.stdout.strip() == "", f"Lean 4 kernel emitted unexpected warnings/errors: {result.stdout}"
