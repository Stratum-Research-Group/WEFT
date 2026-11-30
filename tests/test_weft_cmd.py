"""Unit tests for the WEFT in-depth whole-repo step-by-step playbook CLI (`weft-cmd`)."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import weft_cmd  # noqa: E402


def test_weft_cmd_schema_and_file_paths():
    assert len(weft_cmd.PHASES) == 12
    assert len(weft_cmd.STEPS) >= 50
    ids = [s["id"] for s in weft_cmd.STEPS]
    assert len(ids) == len(set(ids)), "Duplicate step IDs found in weft_cmd.STEPS"

    missing = []
    for s in weft_cmd.STEPS:
        assert s["cmd"].strip()
        assert s["purpose"].strip()
        assert s["expected"].strip()
        assert s["pitfalls"].strip()
        for rel in s["files"]:
            if rel.startswith("checkpoints/"):
                continue  # generated model artifacts, not committed
            if not (REPO_ROOT / rel).exists():
                missing.append((s["id"], rel))
    assert not missing, f"Missing files referenced in weft_cmd.STEPS: {missing}"


def test_weft_cmd_cli_subcommands():
    for args in (
        [],
        ["overview"],
        ["list"],
        ["list", "--phase", "microkernels"],
        ["show", "03.4"],
        ["show", "all", "--markdown"],
        ["search", "krylov"],
        ["run", "fast-verify", "--dry-run"],
    ):
        r = subprocess.run(["./weft-cmd", *args], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert r.returncode == 0, f"./weft-cmd {args} failed: {r.stderr}\n{r.stdout}"

    doc = subprocess.run(["./weft-cmd", "doctor"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    if doc.returncode != 0 and "[MISS]" in doc.stdout:
        import pytest
        pytest.skip("doctor reports missing local tooling (.venv, lean, built binaries) on this machine")
    assert doc.returncode == 0, f"doctor failed:\n{doc.stdout}\n{doc.stderr}"
    assert "WEFT LIVE WORKSPACE DIAGNOSTICS" in doc.stdout
    assert "build/weft-server" in doc.stdout


def test_weft_playbook_doc_in_sync():
    playbook_path = REPO_ROOT / "docs" / "WEFT_STEP_BY_STEP_PLAYBOOK.md"
    assert playbook_path.exists(), "docs/WEFT_STEP_BY_STEP_PLAYBOOK.md not generated"
    r = subprocess.run(["./weft-cmd", "show", "all", "--markdown"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert r.returncode == 0
    assert playbook_path.read_text(encoding="utf-8") == r.stdout
