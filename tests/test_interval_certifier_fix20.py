import time
import mpmath
import torch

from weft.converter import factorize_linear_layer
from weft.e8_polytope import quantize_linear_e8
from weft.interval_certifier import RigorousIntervalQuantizationValidator


def test_interval_certifier_fix20_non_vacuous_and_fast():
    torch.manual_seed(5)
    # 1. Mediocre rank-8 hypercube passes < 1.0 but MUST FAIL FIX 20 non-vacuous gate
    W_small = torch.randn(32, 64) * 0.1
    sub_weak = factorize_linear_layer(W_small, base_rank=8, adaptive_rank=False, num_paths=1, itq_iterations=2)
    cert_weak = RigorousIntervalQuantizationValidator.certify_reconstruction_error(W_small, sub_weak)
    assert cert_weak["is_strictly_bounded_below_one"] is True
    assert cert_weak["is_production_certified"] is False

    # 2. Check exact 50-digit mpmath containment on E8 + X_calib
    e8 = quantize_linear_e8(W_small)
    X_calib = torch.randn(16, 64)
    cert_e8 = RigorousIntervalQuantizationValidator.certify_reconstruction_error(W_small, e8, X_calib=X_calib)
    assert cert_e8["is_production_certified"] is True
    assert cert_e8["weight_cosine_lower_bound"] > 0.99

    mpmath.mp.dps = 50
    w_exact = [mpmath.mpf(float(v)) for v in W_small.flatten().tolist()]
    r_exact = [mpmath.mpf(float(v)) for v in e8.reconstruct_weight().flatten().tolist()]
    diff_norm = mpmath.sqrt(sum((a - b) ** 2 for a, b in zip(w_exact, r_exact)))
    w_norm = mpmath.sqrt(sum(a ** 2 for a in w_exact))
    exact_rel = float(diff_norm / w_norm)
    lo, hi = cert_e8["rel_frobenius_interval"]
    assert lo <= exact_rel <= hi

    # 3. Fast execution (< 0.5s) on 1024x1024 matrix (no O(mn) mpi list allocation bottleneck!)
    W_big = torch.randn(1024, 1024) * 0.05
    e8_big = quantize_linear_e8(W_big)
    t0 = time.time()
    cert_big = RigorousIntervalQuantizationValidator.certify_reconstruction_error(W_big, e8_big)
    dt = time.time() - t0
    assert dt < 0.5, f"Interval certifier too slow on 1024x1024: {dt:.3f}s"
    assert cert_big["is_production_certified"] is True
