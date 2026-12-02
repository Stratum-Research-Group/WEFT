import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def axial_solenoid_bz(z: float, R: float, h: float) -> float:
    """Normalized axial magnetic field B_z(0, z) of a thin solenoid of radius R and half-height h."""
    term_plus = (z + h) / math.sqrt(R * R + (z + h) ** 2)
    term_minus = (z - h) / math.sqrt(R * R + (z - h) ** 2)
    return 0.5 * (term_plus - term_minus)


def ring_magnet_axial_bz(z: float, R1: float = 0.010, R2: float = 0.025, h: float = 0.005) -> float:
    """Exact bound-current superposition: outer (+R2) minus inner (-R1) solenoids."""
    return axial_solenoid_bz(z, R2, h) - axial_solenoid_bz(z, R1, h)


def test_ring_magnet_ferrocell_lean_module_passes():
    res = subprocess.run(
        [sys.executable, "scripts/check_lean_axioms.py", "formal/RingMagnetFerrocellOpticsInvariants.lean"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Lean check failed:\n{res.stdout}\n{res.stderr}"
    assert "OK formal/RingMagnetFerrocellOpticsInvariants.lean" in res.stdout


def test_ring_magnet_reversal_and_conical_extinction_physics():
    # Ring magnet geometry: R1 = 10mm, R2 = 25mm, half-height = 5mm
    bz_center = ring_magnet_axial_bz(0.0)
    bz_far = ring_magnet_axial_bz(0.050)
    assert bz_center < 0.0, f"Expected central field reversal (< 0), got {bz_center}"
    assert bz_far > 0.0, f"Expected far-field dipole positivity (> 0), got {bz_far}"

    # Bisect to verify exact axial magnetic stagnation null z_null where B_z = 0
    lo, hi = 0.0, 0.050
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if ring_magnet_axial_bz(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    z_null = 0.5 * (lo + hi)
    assert abs(ring_magnet_axial_bz(z_null)) < 1e-10
    assert 0.001 < z_null < 0.049

    # Check paper exists with Scientific Canon + Working draft header
    paper = REPO_ROOT / "docs/papers_nicholas_mynhardt/volume_xviii_optics/04_FERROCELL_MAGNETO_OPTICS_RING_MAGNET_NULLS_AND_CONICAL_SCATTERING.md"
    assert paper.exists()
    txt = paper.read_text(encoding="utf-8")
    assert "Working draft" in txt
    assert "Weft.FerrocellOptics.dark_aperture_critical_angle_bound" in txt
