"""
Unit & negative-control tests for WEFT Lean Verification Gates 1, 3, 5, and 6
(`scripts/lean_verification_gates.py`).
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("lean") is None and not os.path.exists(os.path.expanduser("~/.elan/bin/lean")),
    reason="Lean 4 compiler not installed",
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lean_verification_gates as lvg  # noqa: E402


def test_gate1_and_gate3_audit_exists_and_flags_frontier160():
    audit_path = ROOT / "docs/lean_docs/lean_gates_audit.json"
    assert audit_path.exists(), "Run scripts/lean_verification_gates.py first"
    rep = json.loads(audit_path.read_text())

    # Gate 1: all 557 files & 2362 theorems pass exact axiom whitelist
    assert rep["total_lean_files"] == 557
    assert rep["total_theorems_verified"] >= 2360
    assert rep["gate1_exact_axiom_whitelist_pass"] is True
    assert rep["gate1_failures"] == []

    # Gate 3: Frontier160Invariants Nat.le_trans placeholders are automatically caught as scaffolding_only
    th1 = rep["theorems"]["formal/real_conjectures/Frontier160Invariants.lean::Weft.Frontier160.th_001_ant"]
    assert th1["traversals_agree"] is True
    assert th1["scaffolding_only"] is True
    assert th1["eliminator_count"] == 0

    # Gate 3: Genuine Mathlib theorems reach non-trivial constants
    lat = rep["theorems"]["formal/LatticeQuantizationInvariants.lean::Weft.LatticeQuantization.riemannian_eigenvalue_upper_bound"]
    assert lat["traversals_agree"] is True
    assert lat["scaffolding_only"] is False
    assert lat["nontrivial_external_count"] > 0


def test_gate5_claims_manifest_and_negative_controls():
    audit_path = ROOT / "docs/lean_docs/lean_gates_audit.json"
    rep = json.loads(audit_path.read_text())
    claims_path = ROOT / "configs/lean_claims.json"

    ok, fails = lvg.run_gate5_claims(claims_path, rep)
    assert ok is True, f"Live claims manifest failed: {fails}"

    # Negative control 1: trying to claim Frontier160Invariants th_001_ant as a headline claim MUST fail Gate 5
    with tempfile.TemporaryDirectory() as td:
        bad_claims = Path(td) / "bad_claims.json"
        bad_claims.write_text(json.dumps({
            "claims": [{
                "id": "FAKE-RH",
                "title": "Riemann Hypothesis",
                "file": "formal/real_conjectures/Frontier160Invariants.lean",
                "theorem": "Weft.Frontier160.th_001_ant",
                "calibrated_against_theory": "Analytic continuation of zeta(s)",
                "elementary_mechanism_lemma": "Nat.le_trans",
            }]
        }))
        ok_bad, fails_bad = lvg.run_gate5_claims(bad_claims, rep)
        assert ok_bad is False
        assert any("Gate 3 reachability" in f for f in fails_bad)

        # Negative control 2: missing artifact path MUST fail Gate 5 ("absolute shtuka" rule)
        missing_claims = Path(td) / "missing_claims.json"
        missing_claims.write_text(json.dumps({
            "claims": [{
                "id": "MISSING-SHTUKA",
                "title": "Unwritten key definition",
                "file": "formal/NonExistentAbsoluteShtuka.lean",
                "theorem": "Weft.Shtuka.main",
                "calibrated_against_theory": "Shtukas over Z",
                "elementary_mechanism_lemma": "none",
            }]
        }))
        ok_m, fails_m = lvg.run_gate5_claims(missing_claims, rep)
        assert ok_m is False
        assert any("missing artifact file" in f for f in fails_m)


def test_gate6_two_commit_declaration_diff():
    diff_rep = lvg.run_gate6_diff("HEAD~1", "HEAD")
    assert diff_rep["declarations_rev_b"] >= 3200
    assert diff_rep["matched_by_name_and_statement"] > 0
    assert (
        diff_rep["matched_by_name_and_statement"]
        + diff_rep["same_name_modified_statement"]
        + diff_rep["renamed_same_statement"]
        + diff_rep["added"]
        == diff_rep["declarations_rev_b"]
    )
