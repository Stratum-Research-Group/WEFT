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
                x = inp[0].detach()
                captured.setdefault(name, []).append(x.reshape(-1, x.shape[-1]))
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, target_types) and "lm_head" not in name:
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    with torch.no_grad():
        for x in sample_inputs:
            model(x.to(dev) if isinstance(x, torch.Tensor) else x)

    for h in hooks:
        h.remove()

    return {k: torch.cat(v, dim=0).cpu().float() for k, v in captured.items() if v}


def refit_polytope_scales_adamw(
    layer: torch.nn.Module,
    W_orig: torch.Tensor,
    X_calib: torch.Tensor,
    steps: int = 20,
    lr: float = 1e-2,
    anchor_reg: float = 1e-2,
) -> torch.nn.Module:
    """20-step scale-only (block_scale, scale_h, scale_g) AdamW calibration with scale-relative L2 reg and best-loss rollback."""
    if X_calib.numel() == 0:
        return layer
    x = X_calib.to(device=W_orig.device, dtype=torch.float32)
    with torch.no_grad():
        y_ref = torch.matmul(x, W_orig.float().t())
        bias = getattr(layer, "bias", None)
        if bias is None and hasattr(layer, "base_e8"):
            bias = getattr(layer.base_e8, "bias", None)
        if bias is None and hasattr(layer, "base_l24"):
            bias = getattr(layer.base_l24, "bias", None)
        if bias is None and hasattr(layer, "base_1bpw"):
            bias = getattr(layer.base_1bpw, "bias", None)
        if bias is not None:
            y_ref = y_ref + bias.to(device=x.device, dtype=torch.float32)
        y_scale = float(y_ref.pow(2).mean().clamp_min(1e-12))
        init_mse = float(torch.nn.functional.mse_loss(layer(x).float(), y_ref).item())
    params = [p for n, p in layer.named_parameters() if "scale" in n and p.requires_grad]
    if not params:
        return layer
    init_vals = [p.detach().clone() for p in params]
    best_vals = [p.detach().clone() for p in params]
    best_mse = init_mse

    # Scale-invariant AdamW step size: bound per-step update relative to each parameter's initial RMS
    param_groups = []
    for p, p0 in zip(params, init_vals):
        p_rms = float(p0.float().pow(2).mean().sqrt().item())
        eff_lr = lr * min(1.0, max(1e-5, p_rms))
        param_groups.append({"params": [p], "lr": eff_lr})
    opt = torch.optim.AdamW(param_groups)

    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            mse = torch.nn.functional.mse_loss(layer(x).float(), y_ref)
            mse_val = float(mse.detach().item())
            if mse_val < best_mse:
                best_mse = mse_val
                best_vals = [p.detach().clone() for p in params]
            loss = mse / y_scale
            if anchor_reg > 0.0:
                reg = sum(
                    ((p - p0) / p0.abs().mean().clamp_min(1e-6)).pow(2).mean()
                    for p, p0 in zip(params, init_vals)
                )
                loss = loss + anchor_reg * reg
            loss.backward()
            opt.step()

    with torch.no_grad():
        final_mse = float(torch.nn.functional.mse_loss(layer(x).float(), y_ref).item())
        if final_mse > best_mse:
            for p, bv in zip(params, best_vals):
                p.copy_(bv)
        if hasattr(layer, "reconstruct_weight"):
            w_denom = max(float(torch.norm(W_orig.float()).item()), 1e-12)
            ratio = float(torch.norm(layer.reconstruct_weight().float()).item()) / w_denom
            if not (0.2 <= ratio <= 1.8):
                for p, p0 in zip(params, init_vals):
                    p.copy_(p0)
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


def build_default_calib_texts() -> list[str]:
    """Returns a diverse offline multi-domain calibration corpus (math, code, science, prose)."""
    return [
        "Question: What is 15 + 27? Answer: 15 + 27 = 42.",
        "Solve step by step: What is 17 * 24 + 13? First 17 * 24 = 408, then 408 + 13 = 421.",
        "If a train travels at 80 km/h for 2.5 hours, the distance covered is 80 * 2.5 = 200 km.",
        "The quadratic formula states that ax^2 + bx + c = 0 has roots (-b +/- sqrt(b^2 - 4ac)) / (2a).",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "import numpy as np\ndef softmax(x):\n    e = np.exp(x - np.max(x, axis=-1, keepdims=True))\n    return e / np.sum(e, axis=-1, keepdims=True)\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}\n",
        "In linear algebra, an orthogonal matrix Q satisfies Q^T Q = I and preserves Euclidean norms.",
        "The Riemann hypothesis states that every nontrivial zero of the zeta function has real part 1/2.",
        "In 24 dimensions, the Leech lattice achieves the densest possible sphere packing.",
        "The E8 root lattice has 240 minimal vectors of squared norm 2 in 8-dimensional Euclidean space.",
        "The capital of France is Paris, a major European city and a global center for art, fashion, and culture.",
        "Why is the sky blue? Sunlight reaches Earth and scatters in all directions by gases in the atmosphere.",
        "Water boils at 100 degrees Celsius at standard atmospheric pressure of 1 atm.",
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight.",
        "Machine learning models optimize parameters via stochastic gradient descent and backpropagation.",
        "Attention mechanisms compute scaled dot-products between queries, keys, and values.",
        "A binary tree has at most two children per node, typically referred to as left and right.",
        "The speed of light in vacuum is approximately 299,792,458 meters per second.",
        "Newton's second law states that force equals mass times acceleration, F = m * a.",
        "HTTP status code 404 indicates that the requested resource could not be found on the server.",
        "In probability theory, Bayes' theorem relates conditional and marginal probabilities of events.",
        "SQL joins combine rows from two or more tables based on a related column between them.",
    ]


def build_zipf_calib_ids(vocab_size: int, seq_len: int = 128, num_batches: int = 4, seed: int = 0) -> list[torch.Tensor]:
    """Point 8: Samples calibration token IDs proportional to Zipf frequency 1/(rank+1)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32)
    probs = (1.0 / ranks)
    probs = probs / probs.sum()
    batches = []
    for _ in range(num_batches):
        idx = torch.multinomial(probs, seq_len, replacement=True, generator=gen)
        batches.append(idx.unsqueeze(0))
    return batches
