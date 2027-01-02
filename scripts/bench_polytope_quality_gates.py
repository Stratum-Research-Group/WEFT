#!/usr/bin/env python3
"""
scripts/bench_polytope_quality_gates.py
Reproducible Gate G7 / G9 quality benchmark comparing quantization paradigms
on anisotropic transformer-like weights + real activation covariance:
  (a) Baseline unweighted hypercube (num_paths=1, itq=3)
  (b) Strong hypercube (num_paths=2, itq=10)
  (c) Riemannian Sigma_x^{1/2}-calibrated SubBit + closed-form row gain refit
  (d) Block-8D E8 Lattice Polytope quantizer
"""

from __future__ import annotations

import json
import torch
import torch.nn.functional as F

from weft.calibration import refit_row_scales_closed_form
from weft.converter import factorize_linear_layer
from weft.e8_polytope import quantize_linear_e8


@torch.no_grad()
def evaluate_layer(name: str, w_orig: torch.Tensor, layer: torch.nn.Module, x_eval: torch.Tensor) -> dict:
    w_hat = layer.reconstruct_weight().float()
    wf = w_orig.float()
    y_ref = torch.matmul(x_eval, wf.t())
    y_hat = layer(x_eval).float()

    rel_fro = float(torch.norm(wf - w_hat) / torch.norm(wf))
    weight_cosine = float(F.cosine_similarity(wf.flatten(), w_hat.flatten(), dim=0))
    norm_ratio = float(torch.norm(w_hat) / torch.norm(wf))
    out_rel_err = float(torch.norm(y_ref - y_hat) / torch.norm(y_ref).clamp_min(1e-12))

    return {
        "method": name,
        "rel_fro": round(rel_fro, 5),
        "weight_cosine": round(weight_cosine, 5),
        "norm_ratio": round(norm_ratio, 5),
        "output_rel_err": round(out_rel_err, 5),
    }


def run_benchmark(seed: int = 42, m: int = 128, n: int = 256) -> list[dict]:
    torch.manual_seed(seed)
    # Realistic low-rank + heavy-tailed weight matrix and strongly anisotropic activations
    u = torch.randn(m, 48)
    v = torch.randn(48, n)
    w_orig = (u @ v) * 0.03 + torch.randn(m, n) * 0.004

    x = torch.randn(128, n) * 0.1
    x[:, :24] *= 15.0  # dominant activation subspace
    h_diag = (x * x).mean(dim=0)

    sub_weak = factorize_linear_layer(w_orig, base_rank=64, adaptive_rank=False, num_paths=1, itq_iterations=3)
    sub_strong = factorize_linear_layer(w_orig, base_rank=64, adaptive_rank=False, num_paths=2, itq_iterations=10)
    sub_riemannian = factorize_linear_layer(
        w_orig, base_rank=64, adaptive_rank=False, num_paths=2, itq_iterations=10, hessian_diag=h_diag
    )
    sub_riemannian = refit_row_scales_closed_form(sub_riemannian, w_orig, x, layer_name="bench")
    e8_layer = quantize_linear_e8(w_orig, hessian_diag=h_diag)

    results = [
        evaluate_layer("hypercube_p1_itq3", w_orig, sub_weak, x),
        evaluate_layer("hypercube_p2_itq10", w_orig, sub_strong, x),
        evaluate_layer("riemannian_p2_refit", w_orig, sub_riemannian, x),
        evaluate_layer("e8_lattice_polytope", w_orig, e8_layer, x),
    ]
    return results


if __name__ == "__main__":
    rows = run_benchmark()
    print(json.dumps(rows, indent=2))
