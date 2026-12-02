import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

UPGRADED_MODULES = [
    "formal/LatticeQuantizationInvariants.lean",
    "formal/VoronoiDelaunayQuantizationInvariants.lean",
    "formal/TropicalPolytopeInvariants.lean",
    "formal/PolytopeRMSNormInvariants.lean",
    "formal/real_conjectures/PopcountGemvInvariants.lean",
    "formal/real_conjectures/TernaryPopcountInvariants.lean",
    "formal/real_conjectures/SoftmaxInvariants.lean",
    "formal/real_conjectures/SwiGLUInvariants.lean",
]

VOLUME_XXXVII_CHAPTERS = [
    (
        "docs/papers_nicholas_mynhardt/volume_xxxvii_high_dimensional_polytope_geometry/"
        "01_LATTICE_SPHERE_PACKING_AND_RIEMANNIAN_ITQ.md",
        "Weft.LatticeQuantization.e8_vs_hypercube_distortion_gain",
    ),
    (
        "docs/papers_nicholas_mynhardt/volume_xxxvii_high_dimensional_polytope_geometry/"
        "02_VORONOI_POLYTOPE_CODEBOOKS_AND_COSINE_ROUTING.md",
        "Weft.VoronoiQuantization.voronoi_cell_convex",
    ),
    (
        "docs/papers_nicholas_mynhardt/volume_xxxvii_high_dimensional_polytope_geometry/"
        "03_TROPICAL_NEWTON_POLYTOPES_AND_SPARSE_FACET_MOE.md",
        "Weft.TropicalPolytope.tropical_max_lipschitz",
    ),
    (
        "docs/papers_nicholas_mynhardt/volume_xxxvii_high_dimensional_polytope_geometry/"
        "04_HYPERSPHERICAL_RMSNORM_AND_PRODUCT_MANIFOLD_EMBEDDINGS.md",
        "Weft.PolytopeRMSNorm.rmsnorm_scale_invariance",
    ),
]


def test_polytope_and_engine_modules_zero_axioms():
    res = subprocess.run(
        [sys.executable, "scripts/check_lean_axioms.py", "--jobs", "4", *UPGRADED_MODULES],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Axiom check failed:\n{res.stdout}\n{res.stderr}"
    for mod in UPGRADED_MODULES:
        assert f"OK {mod}" in res.stdout


@pytest.mark.parametrize("rel_path,anchor", VOLUME_XXXVII_CHAPTERS)
def test_volume_xxxvii_canon_and_lean_anchors(rel_path: str, anchor: str):
    p = REPO_ROOT / rel_path
    assert p.exists(), f"Missing chapter: {p}"
    text = p.read_text(encoding="utf-8")
    assert "Working draft" in text
    assert anchor in text
    for stage in ("Stage 1:", "Stage 2:", "Stage 3:", "Stage 4:", "Stage 5:"):
        assert stage in text
