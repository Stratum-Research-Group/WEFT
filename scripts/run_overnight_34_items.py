#!/usr/bin/env python3
"""
Automated 34-Item Overnight Verification, Benchmark, and Audit Suite for WEFT.
Writes a full report to docs/OVERNIGHT_34_ITEMS_REPORT.md.
"""
import subprocess
import time
from pathlib import Path

ITEMS = [
    ("01. Lean Public Verification (5-step + zero-warning + zero-pure-core)", ["bash", "scripts/verify_lean_public.sh"]),
    ("02. Mathlib Proof Integrity Audit", ["python3", "scripts/verify_mathlib_proof_integrity.py", "--require-zero-pure-core"]),
    ("03. Lean Axiom & Sorry Audit", ["python3", "scripts/audit_lean_axioms.py"]),
    ("04. E8 Incoherent Container & Pack-Int4 Tests", ["uv", "run", "pytest", "tests/test_e8_incoherent_container.py", "-q"]),
    ("05. Leech24 Container & AVX-512 C++ Parity Tests", ["uv", "run", "pytest", "tests/test_leech24_avx512_cpp.py", "-q"]),
    ("06. Incoherent E8 AVX-512 C++ Parity Tests", ["uv", "run", "pytest", "tests/test_incoherent_e8_avx512_cpp.py", "-q"]),
    ("07. Polytope Container Inference Tests", ["uv", "run", "pytest", "tests/test_serve_any_polytope.py", "-q"]),
    ("08. Converter Calibration E2E Tests", ["uv", "run", "pytest", "tests/test_converter_calibration_e2e.py", "-q"]),
    ("09. E8 LDLQ / GPTQ Quality Tests", ["uv", "run", "pytest", "tests/test_e8_ldlq_quality.py", "-q"]),
    ("10. WSP Fault Detection & Repair Tests", ["uv", "run", "pytest", "tests/test_wsp_fault_repair.py", "-q"]),
    ("11. Polytope Pretraining Homotopy Tests", ["uv", "run", "pytest", "tests/test_polytope_pretraining.py", "-q"]),
    ("12. AVX-512 Polytope Batch=1 Latency Benchmark", ["uv", "run", "python", "scripts/bench_avx512_polytope.py"]),
    ("13. Polytope Pretraining Sweep Benchmark", ["uv", "run", "python", "scripts/bench_polytope_pretraining.py", "--steps", "5", "--sweep"]),
    ("14. Bio Lean: BasalForebrainACh", ["uv", "run", "pytest", "tests/test_basal_forebrain_ach.py", "-q"]),
    ("15. Bio Lean: CnFEscapeLocomotion", ["uv", "run", "pytest", "tests/test_cnf_escape_locomotion.py", "-q"]),
    ("16. Bio Lean: DorsalRaphe5HT", ["uv", "run", "pytest", "tests/test_dorsal_raphe_5ht.py", "-q"]),
    ("17. Bio Lean: LateralHabenula", ["uv", "run", "pytest", "tests/test_lateral_habenula.py", "-q"]),
    ("18. Bio Lean: LCNEModulation", ["uv", "run", "pytest", "tests/test_lc_ne_modulation.py", "-q"]),
    ("19. Bio Lean: NeuromodulatorySynthesis", ["uv", "run", "pytest", "tests/test_neuromodulatory_synthesis.py", "-q"]),
    ("20. Bio Lean: ThalamicReticularFiltering", ["uv", "run", "pytest", "tests/test_thalamic_reticular_filtering.py", "-q"]),
    ("21. Bio Lean: VTADopaminePlasticity", ["uv", "run", "pytest", "tests/test_vta_dopamine_plasticity.py", "-q"]),
    ("22. Check WeightSpaceProgrammingInvariants.lean", ["lake", "env", "lean", "formal/WeightSpaceProgrammingInvariants.lean"]),
    ("23. Check RingMagnetFerrocellOpticsInvariants.lean", ["lake", "env", "lean", "formal/RingMagnetFerrocellOpticsInvariants.lean"]),
    ("24. Check HadamardIncoherenceInvariants.lean", ["lake", "env", "lean", "formal/HadamardIncoherenceInvariants.lean"]),
    ("25. Check LeechLatticeGolayInvariants.lean", ["lake", "env", "lean", "formal/LeechLatticeGolayInvariants.lean"]),
    ("26. Check PolytopeMoEInvariants.lean", ["lake", "env", "lean", "formal/PolytopeMoEInvariants.lean"]),
    ("27. Check TropicalPolytopeInvariants.lean", ["lake", "env", "lean", "formal/TropicalPolytopeInvariants.lean"]),
    ("28. Check VoronoiDelaunayQuantizationInvariants.lean", ["lake", "env", "lean", "formal/VoronoiDelaunayQuantizationInvariants.lean"]),
    ("29. Check LatticeQuantizationInvariants.lean", ["lake", "env", "lean", "formal/LatticeQuantizationInvariants.lean"]),
    ("30. Check PolytopeRMSNormInvariants.lean", ["lake", "env", "lean", "formal/PolytopeRMSNormInvariants.lean"]),
    ("31. Check AdapterSaturationInvariants.lean", ["lake", "env", "lean", "formal/real_conjectures/AdapterSaturationInvariants.lean"]),
    ("32. Check ConditionalConjectures.lean", ["lake", "env", "lean", "formal/real_conjectures/ConditionalConjectures.lean"]),
    ("33. Check DeepRetentionInvariants.lean", ["lake", "env", "lean", "formal/real_conjectures/DeepRetentionInvariants.lean"]),
    ("34. Check Frontier160Invariants.lean", ["lake", "env", "lean", "formal/real_conjectures/Frontier160Invariants.lean"]),
]


def main():
    lines = ["# WEFT Overnight 34-Item Automated Report\n", "| # | Item | Status | Time (s) |", "|---|---|---|---|"]
    passed = 0
    for name, cmd in ITEMS:
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        ok = res.returncode == 0
        if ok:
            passed += 1
        status = "PASS" if ok else f"FAIL ({res.returncode})"
        lines.append(f"| {name.split('.')[0]} | {name} | {status} | {dt:.2f} |")
        print(f"[{status}] {name} ({dt:.2f}s)", flush=True)
    lines.append(f"\n**Summary:** {passed}/{len(ITEMS)} passed.\n")
    Path("docs/OVERNIGHT_34_ITEMS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
