"""
Floating-Point Binary64 Error-Bound Validator for WEFT Quantization.
Uses Higham's binary64 summation bound gamma_N = (N*u)/(1 - N*u) and mpmath.mpi
to wrap the final scalar reduction sums (sum of squares, dot product) after
reconstructing W_rec and residuals in PyTorch float64.

NOTE (scope limitation): This module does NOT perform interval arithmetic over
the matrix multiplication inside _reconstruct_f64() or torch.matmul(x64, w_rec64.t()),
nor over the subtraction diff64 = w64 - w_rec64. It therefore is NOT a rigorous
end-to-end interval enclosure of quantization/matmul rounding error.
"""

from typing import Dict, Any, Optional
import torch
import mpmath

mpmath.mp.dps = 25


class RigorousIntervalQuantizationValidator:
    """Computes binary64 reduction-sum error intervals for Frobenius error, cosine, norm ratio, and activation error.

    Class name is retained for API compatibility; see module docstring for scope limitations.
    """

    @staticmethod
    def _gamma_n(n_ops: int) -> float:
        u = 2.0 ** -53
        nu = float(max(n_ops, 1)) * u
        return nu / max(1.0 - nu, 1e-12)

    @staticmethod
    def _reconstruct_f64(layer) -> torch.Tensor:
        if hasattr(layer, "u_packed") and hasattr(layer, "unpack_bitboard"):
            w_rec = torch.zeros((layer.out_features, layer.in_features), dtype=torch.float64)
            for p in range(layer.num_paths):
                u_b = layer.unpack_bitboard(layer.u_packed[p], layer.rank).to(torch.float64).cpu()
                v_b = layer.unpack_bitboard(layer.v_packed[p], layer.rank).to(torch.float64).cpu()
                h = layer.scale_h[p].to(torch.float64).cpu().unsqueeze(1)
                l = layer.scale_l[p].to(torch.float64).cpu()
                g = layer.scale_g[p].to(torch.float64).cpu().unsqueeze(0)
                w_rec += (h * (u_b * l.unsqueeze(0) @ v_b.t())) * g
            return w_rec
        return layer.reconstruct_weight().detach().cpu().to(torch.float64)

    @staticmethod
    def _sqrt_iv(iv: mpmath.ctx_iv.ivmpf) -> mpmath.ctx_iv.ivmpf:
        return mpmath.mpi(mpmath.sqrt(max(0.0, float(iv.a))), mpmath.sqrt(max(0.0, float(iv.b))))
    @classmethod
    def _enclose_sum(cls, val: float, gamma: float) -> mpmath.ctx_iv.ivmpf:
        lo = max(0.0, val * (1.0 - gamma))
        hi = val * (1.0 + gamma)
        if lo > hi:
            lo, hi = hi, lo
        return mpmath.mpi(lo, hi)

    @classmethod
    def certify_reconstruction_error(
        cls,
        W: torch.Tensor,
        quant_layer,
        X_calib: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Computes binary64 reduction-sum intervals (NOT end-to-end matmul enclosures) for:
          - relative Frobenius error ||W - W_rec||_F / ||W||_F
          - weight cosine similarity <W, W_rec> / (||W||_F ||W_rec||_F)
          - Frobenius norm ratio ||W_rec||_F / ||W||_F
          - optional activation output error ||(W - W_rec) X^T||_F / ||W X^T||_F
        """
        w64 = W.detach().cpu().to(torch.float64)
        m, n = w64.shape
        w_rec64 = cls._reconstruct_f64(quant_layer)
        diff64 = w64 - w_rec64

        gamma = cls._gamma_n(m * n + 8)

        diff_sq_iv = cls._enclose_sum(float(torch.sum(diff64 * diff64).item()), gamma)
        w_sq_iv = cls._enclose_sum(float(torch.sum(w64 * w64).item()), gamma)
        rec_sq_iv = cls._enclose_sum(float(torch.sum(w_rec64 * w_rec64).item()), gamma)

        dot_raw = float(torch.sum(w64 * w_rec64).item())
        abs_dot_sum = float(torch.sum(torch.abs(w64 * w_rec64)).item())
        dot_err = gamma * abs_dot_sum
        dot_iv = mpmath.mpi(dot_raw - dot_err, dot_raw + dot_err)

        norm_diff_iv = cls._sqrt_iv(diff_sq_iv)
        norm_w_iv = cls._sqrt_iv(w_sq_iv)
        norm_rec_iv = cls._sqrt_iv(rec_sq_iv)

        rel_err_iv = norm_diff_iv / norm_w_iv
        norm_ratio_iv = norm_rec_iv / norm_w_iv
        cos_iv = dot_iv / (norm_w_iv * norm_rec_iv)

        err_min, err_max = float(rel_err_iv.a), float(rel_err_iv.b)
        cos_min = max(-1.0, float(cos_iv.a))
        cos_max = min(1.0, float(cos_iv.b))
        nr_min, nr_max = float(norm_ratio_iv.a), float(norm_ratio_iv.b)
        nr_mid = 0.5 * (nr_min + nr_max)

        out: Dict[str, Any] = {
            "matrix_shape": f"{m}x{n}",
            "num_paths": getattr(quant_layer, "num_paths", getattr(quant_layer, "num_shells", 1)),
            "rank": getattr(quant_layer, "rank", 0),
            "rel_frobenius_interval": [err_min, err_max],
            "rel_frobenius_midpoint": 0.5 * (err_min + err_max),
            "interval_radius": 0.5 * (err_max - err_min),
            "certified_upper_bound": err_max,
            "is_strictly_bounded_below_one": err_max < 1.0,
            "weight_cosine_interval": [cos_min, cos_max],
            "weight_cosine_lower_bound": cos_min,
            "norm_ratio_interval": [nr_min, nr_max],
            "norm_ratio_midpoint": nr_mid,
            "enclosure_scope": "binary64_reduction_only",
            # FIX 20 / Gate G7 non-vacuous certification:
            "is_production_certified": bool(err_max < 0.50 and cos_min > 0.85 and 0.2 <= nr_mid <= 2.0),
        }

        if X_calib is not None and X_calib.numel() > 0:
            x64 = X_calib.detach().cpu().to(torch.float64)
            y_ref = torch.matmul(x64, w64.t())
            y_hat = torch.matmul(x64, w_rec64.t())
            y_diff = y_ref - y_hat
            g_out = cls._gamma_n(y_ref.numel() + n + 8)
            yd_iv = cls._enclose_sum(float(torch.sum(y_diff * y_diff).item()), g_out)
            yr_iv = cls._enclose_sum(float(torch.sum(y_ref * y_ref).item()), g_out)
            out_rel_iv = cls._sqrt_iv(yd_iv) / cls._sqrt_iv(yr_iv)
            out["output_rel_err_interval"] = [float(out_rel_iv.a), float(out_rel_iv.b)]

        return out
