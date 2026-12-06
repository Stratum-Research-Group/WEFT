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


_SHARED_SIGNS_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def get_shared_rademacher_signs(dim: int, seed: int = 0, device: torch.device | str = "cpu") -> torch.Tensor:
    """Point 13: Shares deterministic Rademacher sign frames across layers of identical width."""
    key = (int(dim), int(seed), str(device))
    if key not in _SHARED_SIGNS_CACHE:
        _SHARED_SIGNS_CACHE[key] = make_rademacher_signs(dim, seed=seed, device=device)
    return _SHARED_SIGNS_CACHE[key]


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


_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_hadamard_matrix(block_dim: int, device: torch.device) -> torch.Tensor:
    key = (block_dim, str(device))
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    n = 1
    while n < block_dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        n *= 2
    h = (h / math.sqrt(float(block_dim))).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _try_triton_incoherence(
    x: torch.Tensor,
    signs: torch.Tensor,
    block_dim: int,
    smooth_scales: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if x.device.type != "cuda" or block_dim <= 1 or block_dim > 32 or torch.is_grad_enabled():
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_incoherence, "_kernel"):
        @triton.jit
        def _fwht_signs_kernel(
            x_ptr, s_ptr, sq_ptr, h_ptr, out_ptr,
            num_blocks_total, d, BLOCK_D: tl.constexpr, HAS_SQ: tl.constexpr,
        ):
            pid = tl.program_id(0)
            if pid >= num_blocks_total:
                return
            col_base = (pid * BLOCK_D) % d
            offs = tl.arange(0, BLOCK_D)
            xv = tl.load(x_ptr + pid * BLOCK_D + offs).to(tl.float32)
            if HAS_SQ:
                sqv = tl.load(sq_ptr + col_base + offs).to(tl.float32)
                xv = xv / sqv
            sv = tl.load(s_ptr + col_base + offs).to(tl.float32)
            xs = xv * sv
            # Matrix-vector multiply with orthonormal Hadamard matrix H_B
            mat_offs = offs[:, None] * BLOCK_D + offs[None, :]
            hmat = tl.load(h_ptr + mat_offs)
            out = tl.sum(hmat * xs[None, :], axis=1)
            tl.store(out_ptr + pid * BLOCK_D + offs, out)

        _try_triton_incoherence._kernel = _fwht_signs_kernel

    orig_shape = x.shape
    d = orig_shape[-1]
    num_blocks_total = x.numel() // block_dim
    hmat = _get_hadamard_matrix(block_dim, x.device)
    out = torch.empty(orig_shape, device=x.device, dtype=torch.float32)
    xc = x if x.is_contiguous() else x.contiguous()
    signs_f = signs if (signs.device == x.device and signs.dtype == torch.float32 and signs.is_contiguous()) else signs.to(device=x.device, dtype=torch.float32).contiguous()
    has_sq = smooth_scales is not None
    if has_sq:
        sq_f = smooth_scales if (smooth_scales.device == x.device and smooth_scales.dtype == torch.float32 and smooth_scales.is_contiguous()) else smooth_scales.to(device=x.device, dtype=torch.float32).contiguous()
    else:
        sq_f = signs_f
    _try_triton_incoherence._kernel[(num_blocks_total,)](
        xc,
        signs_f,
        sq_f,
        hmat,
        out,
        num_blocks_total,
        d,
        BLOCK_D=block_dim,
        HAS_SQ=has_sq,
    )
    return out if out.dtype == x.dtype else out.to(x.dtype)


def apply_incoherence_transform(
    x: torch.Tensor,
    signs: torch.Tensor,
    block_dim: int = 32,
    smooth_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes normalized H_B ((x / smooth_scales) * signs)."""
    y_triton = _try_triton_incoherence(x, signs, block_dim, smooth_scales=smooth_scales)
    if y_triton is not None:
        return y_triton
    x_in = x / smooth_scales.to(device=x.device, dtype=x.dtype) if smooth_scales is not None else x
    return fwht(x_in * signs.to(device=x.device, dtype=x.dtype), block_dim=block_dim)


def _try_triton_invert_incoherence(y: torch.Tensor, signs: torch.Tensor, block_dim: int) -> torch.Tensor | None:
    if y.device.type != "cuda" or block_dim <= 1 or block_dim > 32 or torch.is_grad_enabled():
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_invert_incoherence, "_kernel"):
        @triton.jit
        def _inv_fwht_signs_kernel(
            y_ptr, s_ptr, h_ptr, out_ptr,
            num_blocks_total, d, BLOCK_D: tl.constexpr,
        ):
            pid = tl.program_id(0)
            if pid >= num_blocks_total:
                return
            col_base = (pid * BLOCK_D) % d
            offs = tl.arange(0, BLOCK_D)
            yv = tl.load(y_ptr + pid * BLOCK_D + offs).to(tl.float32)
            sv = tl.load(s_ptr + col_base + offs).to(tl.float32)
            mat_offs = offs[:, None] * BLOCK_D + offs[None, :]
            hmat = tl.load(h_ptr + mat_offs)
            out = tl.sum(hmat * yv[None, :], axis=1) * sv
            tl.store(out_ptr + pid * BLOCK_D + offs, out)

        _try_triton_invert_incoherence._kernel = _inv_fwht_signs_kernel

    orig_shape = y.shape
    d = orig_shape[-1]
    num_blocks_total = y.numel() // block_dim
    hmat = _get_hadamard_matrix(block_dim, y.device)
    out = torch.empty_like(y, dtype=torch.float32)
    _try_triton_invert_incoherence._kernel[(num_blocks_total,)](
        y.contiguous(),
        signs.to(device=y.device, dtype=torch.float32).contiguous(),
        hmat,
        out,
        num_blocks_total,
        d,
        BLOCK_D=block_dim,
    )
    return out.reshape(orig_shape).to(y.dtype)


def invert_incoherence_transform(y: torch.Tensor, signs: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Exact orthogonal inverse: signs * H_B(y) = x."""
    x_triton = _try_triton_invert_incoherence(y, signs, block_dim)
    if x_triton is not None:
        return x_triton
    return fwht(y, block_dim=block_dim) * signs.to(device=y.device, dtype=y.dtype)
