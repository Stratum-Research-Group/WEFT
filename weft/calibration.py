"""
WEFT Riemannian Activation-Covariance Calibration & Closed-Form Output Gain Refit
Implements FIX 14 (per-projection forward-hook activation capture) and FIX 15(c)
(closed-form per-row gain h_i* = <yhat_i, y_i> / ||yhat_i||^2 on captured activations).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional
import torch
import torch.nn as nn

from weft.converter import check_reconstruction_norm
from weft.format import WeftSubBitLinear


@torch.no_grad()
def capture_linear_activation_stats(
    model: nn.Module,
    input_batches: Iterable[torch.Tensor],
    max_samples_per_layer: int = 256,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    Run `model` over calibration `input_batches` and capture per-nn.Linear:
      - `hessian_diag`: E[x_j^2] across batch/sequence tokens of shape (in_features,)
      - `activations`: sample input matrix X of shape (N, in_features)
    """
    model_was_training = model.training
    model.eval()

    acc_sq: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    samples: Dict[str, List[torch.Tensor]] = {}
    handles = []

    def _make_hook(name: str):
        def _hook(_mod, inp, _out):
            if not inp:
                return
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu()
            sq = (x * x).sum(dim=0)
            if name not in acc_sq:
                acc_sq[name] = sq
                counts[name] = x.shape[0]
                samples[name] = []
            else:
                acc_sq[name] += sq
                counts[name] += x.shape[0]

            kept = sum(t.shape[0] for t in samples[name])
            if kept < max_samples_per_layer:
                take = min(max_samples_per_layer - kept, x.shape[0])
                samples[name].append(x[:take])

        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(_make_hook(name)))

    try:
        for batch in input_batches:
            model(batch)
    finally:
        for h in handles:
            h.remove()
        if model_was_training:
            model.train()

    stats: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, sq_sum in acc_sq.items():
        cnt = max(counts[name], 1)
        stats[name] = {
            "hessian_diag": sq_sum / float(cnt),
            "activations": torch.cat(samples[name], dim=0) if samples[name] else torch.empty(0),
        }
    return stats


@torch.no_grad()
def refit_row_scales_closed_form(
    layer: WeftSubBitLinear,
    W_orig: torch.Tensor,
    X_calib: torch.Tensor,
    layer_name: str = "layer",
) -> WeftSubBitLinear:
    """
    FIX 15(c): Closed-form per-row gain refit against captured calibration outputs:
      gamma_i = <yhat_i, y_i> / ||yhat_i||^2
    where y = X_calib @ W_orig^T and yhat is the unbiased sub-bit projection output.
    """
    if X_calib.numel() == 0:
        return layer

    device = layer.u_packed[0].device
    x = X_calib.to(device=device, dtype=torch.float32)
    w = W_orig.to(device=device, dtype=torch.float32)

    y_ref = torch.matmul(x, w.t())  # (N, out_features)
    saved_bias = layer.bias.data.clone() if layer.bias is not None else None
    if layer.bias is not None:
        layer.bias.data.zero_()
    y_hat = layer(x).float()
    if saved_bias is not None:
        layer.bias.data.copy_(saved_bias)

    num = (y_hat * y_ref).sum(dim=0)
    den = (y_hat * y_hat).sum(dim=0).clamp_min(1e-8)
    gamma = torch.clamp(num / den, min=0.25, max=4.0)

    for p in range(layer.num_paths):
        new_h = layer.scale_h[p].data.float() * gamma
        layer.scale_h[p].data.copy_(new_h.to(torch.float16))

    check_reconstruction_norm(layer_name, w, layer)
    return layer


def capture_model_calib_inputs(model: torch.nn.Module, sample_inputs) -> dict:
    """Hooks all Linear/Conv1D modules and captures concatenated input activations for calibration."""
    try:
        from transformers.pytorch_utils import Conv1D
        target_types = (torch.nn.Linear, Conv1D)
    except Exception:
        target_types = (torch.nn.Linear,)

    captured = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod, inp, _out):
            if inp and isinstance(inp[0], torch.Tensor):
                x = inp[0].detach().cpu().float()
                captured.setdefault(name, []).append(x.reshape(-1, x.shape[-1]))
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, target_types) and "lm_head" not in name:
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        for x in sample_inputs:
            model(x)

    for h in hooks:
        h.remove()

    return {k: torch.cat(v, dim=0) for k, v in captured.items() if v}


def refit_polytope_scales_adamw(
    layer: torch.nn.Module,
    W_orig: torch.Tensor,
    X_calib: torch.Tensor,
    steps: int = 20,
    lr: float = 1e-2,
) -> torch.nn.Module:
    """20-step scale-only (block_scale, scale_h, scale_g) AdamW calibration against X_calib @ W_orig^T."""
    if X_calib.numel() == 0:
        return layer
    x = X_calib.to(device=W_orig.device, dtype=torch.float32)
    with torch.no_grad():
        y_ref = torch.matmul(x, W_orig.float().t())
        bias = getattr(layer, "bias", None)
        if bias is None and hasattr(layer, "base_e8"):
            bias = getattr(layer.base_e8, "bias", None)
        if bias is not None:
            y_ref = y_ref + bias.to(device=x.device, dtype=torch.float32)
    params = [p for n, p in layer.named_parameters() if "scale" in n and p.requires_grad]
    if not params:
        return layer
    opt = torch.optim.AdamW(params, lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(layer(x).float(), y_ref)
            loss.backward()
            opt.step()
    return layer


def compute_smoothquant_scales(
    W: torch.Tensor,
    X_calib: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Computes per-channel SmoothQuant migration scales s_j = max|X_j|^alpha / max|W_j|^(1-alpha)."""
    x_max = X_calib.float().reshape(-1, W.shape[1]).abs().amax(dim=0).clamp_min(1e-5)
    w_max = W.float().abs().amax(dim=0).clamp_min(1e-5)
    return (x_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(1e-3, 1e3)


def procrustes_align_activations(H_quant: torch.Tensor, H_ref: torch.Tensor):
    """
    Plato's Key (Hazy Research, 2026): Closed-form orthogonal Procrustes rotation R
    and global scale alpha minimizing ||alpha * H_quant @ R - H_ref||_F.
    """
    hq = H_quant.float().reshape(-1, H_quant.shape[-1])
    hr = H_ref.float().reshape(-1, H_ref.shape[-1])
    u, _, vt = torch.linalg.svd(hq.t() @ hr, full_matrices=False)
    R = u @ vt
    aligned = hq @ R
    denom = (aligned * aligned).sum().clamp_min(1e-8)
    alpha = (aligned * hr).sum() / denom
    return R, float(alpha.item())
