"""
WEFT Orthogonal Walsh-Hadamard Incoherence Preconditioning.
Applies deterministic block-normalized FWHT with diagonal Rademacher signs D in {-1, +1}^d:
  T(x) = FWHT_B(x * D)
Since FWHT_B is symmetric and orthogonal (H^T = H = H^{-1}), T^{-1}(y) = D * FWHT_B(y).
Spreads severe weight/activation channel outliers uniformly across blocks prior to E8/Leech quantization.
"""

from __future__ import annotations

import math
import torch


def choose_block_dim(dim: int, max_block: int = 32) -> int:
    """Largest power-of-2 <= max_block that evenly divides `dim`, falling back to 1."""
    b = max_block
    while b > 1:
        if dim % b == 0:
            return b
        b //= 2
    return 1


def make_rademacher_signs(dim: int, seed: int = 0, device: torch.device | str = "cpu") -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (dim,), generator=gen)
    return (bits.float() * 2.0 - 1.0).to(device)


def fwht(x: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Normalized orthogonal Fast Walsh-Hadamard Transform along blocks of `block_dim` on last axis."""
    if block_dim <= 1:
        return x
    if (block_dim & (block_dim - 1)) != 0:
        raise ValueError(f"block_dim must be a power of 2, got {block_dim}")
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % block_dim != 0:
        raise ValueError(f"last dim {d} must be divisible by block_dim {block_dim}")

    y = x.float().reshape(-1, d // block_dim, block_dim)
    h = 1
    while h < block_dim:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2)
        h *= 2
    y = y.reshape(orig_shape) / math.sqrt(float(block_dim))
    return y.to(x.dtype)


def apply_incoherence_transform(x: torch.Tensor, signs: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Computes normalized H_B (x * signs)."""
    return fwht(x * signs.to(device=x.device, dtype=x.dtype), block_dim=block_dim)


def invert_incoherence_transform(y: torch.Tensor, signs: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Exact orthogonal inverse: signs * H_B(y) = x."""
    return fwht(y, block_dim=block_dim) * signs.to(device=y.device, dtype=y.dtype)
