"""
WEFT Sensitivity-Allocated Rank & Multi-Shell Budgeter (FIX 16).
Allocates ranks (multiples of 32 for bitboard packing) greedily by measured
output error reduction per added bit on real calibration activations.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple
import torch

from weft.converter import factorize_linear_layer


@torch.no_grad()
def allocate_ranks_by_sensitivity(
    weights: Dict[str, torch.Tensor],
    activations: Dict[str, torch.Tensor],
    target_avg_bpw: float = 0.70,
    candidate_ranks: Tuple[int, ...] = (32, 64, 128, 256),
    num_paths: int = 2,
    itq_iterations: int = 6,
) -> Dict[str, int]:
    """
    Greedy error-drop-per-added-bit rank allocator across layers.
    Returns {layer_name: chosen_rank}.
    """
    ranks_sorted = sorted(candidate_ranks)
    valid_ranks: Dict[str, list[int]] = {}
    errors: Dict[str, Dict[int, float]] = {}
    bits_table: Dict[str, Dict[int, float]] = {}

    total_nominal_weights = sum(w.numel() for w in weights.values())
    bit_budget = target_avg_bpw * float(total_nominal_weights)

    chosen_idx: Dict[str, int] = {}
    for name, w in weights.items():
        m, n = w.shape
        x = activations[name].to(device=w.device, dtype=torch.float32)
        y_ref = torch.matmul(x, w.float().t())
        y_norm_sq = float((y_ref * y_ref).sum().clamp_min(1e-12).item())
        hessian_diag = (x * x).mean(dim=0)

        layer_ranks = sorted({max(1, min(min(m, n), r)) for r in ranks_sorted})
        valid_ranks[name] = layer_ranks
        errors[name] = {}
        bits_table[name] = {}
        for r in layer_ranks:
            sub = factorize_linear_layer(
                w,
                base_rank=r,
                adaptive_rank=False,
                num_paths=num_paths,
                itq_iterations=itq_iterations,
                hessian_diag=hessian_diag,
            )
            y_hat = sub(x).float()
            rel_mse = float(((y_hat - y_ref) ** 2).sum().item()) / y_norm_sq
            errors[name][r] = rel_mse
            bits_table[name][r] = sub.bits_per_weight() * float(m * n)
        chosen_idx[name] = 0

    current_bits = sum(bits_table[name][valid_ranks[name][chosen_idx[name]]] for name in weights)

    while True:
        best_gain_per_bit = 0.0
        best_layer = None
        for name in weights:
            idx = chosen_idx[name]
            lranks = valid_ranks[name]
            if idx + 1 >= len(lranks):
                continue
            r_cur = lranks[idx]
            r_next = lranks[idx + 1]
            delta_bits = bits_table[name][r_next] - bits_table[name][r_cur]
            if delta_bits <= 0 or current_bits + delta_bits > bit_budget:
                continue
            err_drop = errors[name][r_cur] - errors[name][r_next]
            gain_per_bit = err_drop / delta_bits
            if gain_per_bit > best_gain_per_bit:
                best_gain_per_bit = gain_per_bit
                best_layer = name

        if best_layer is None:
            break
        idx = chosen_idx[best_layer]
        r_cur = valid_ranks[best_layer][idx]
        r_next = valid_ranks[best_layer][idx + 1]
        current_bits += bits_table[best_layer][r_next] - bits_table[best_layer][r_cur]
        chosen_idx[best_layer] = idx + 1

    return {name: valid_ranks[name][chosen_idx[name]] for name in weights}
