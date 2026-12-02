"""
WEFT 24D Extended Binary Golay Code (G_24) & Leech Lattice (Lambda_24) Polytope Quantizer.
Builds the canonical (24, 12, 8) extended Golay code G_24 over GF(2), converts 24D blocks
via Conway-Sloane / coset Golay decoding, and provides quantized Leech24PolytopeLinear layers.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn


# 12x12 circulant parity submatrix P from the quadratic-residue extended Golay code G_24 = [I_12 | P]
_GOLAY_P_ROWS = [
    [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1],
    [0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1],
    [1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1],
    [1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1],
    [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1],
    [0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1],
    [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1],
    [0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
]


def build_golay24_codewords() -> torch.Tensor:
    """Returns all 4096 codewords of the (24, 12, 8) extended Golay code in {0, 1}^{4096 x 24}."""
    P = torch.tensor(_GOLAY_P_ROWS, dtype=torch.int64)
    G = torch.cat([torch.eye(12, dtype=torch.int64), P], dim=1)  # (12, 24)
    msgs = ((torch.arange(4096, dtype=torch.int64).unsqueeze(1) >> torch.arange(12)) & 1)  # (4096, 12)
    return (msgs @ G) & 1


_GOLAY_CACHE: Optional[torch.Tensor] = None


def _get_golay_bipolar(device: torch.device) -> torch.Tensor:
    global _GOLAY_CACHE
    if _GOLAY_CACHE is None:
        cw = build_golay24_codewords().float()
        # Bipolar GF(2) embedding {0, 1} -> {-1, +1} on sphere radius sqrt(24)
        _GOLAY_CACHE = cw * 2.0 - 1.0
    return _GOLAY_CACHE.to(device)


@torch.no_grad()
def nearest_golay_leech24(x: torch.Tensor) -> torch.Tensor:
    """
    24D Construction-B / Golay-coset Leech shell lattice quantizer:
    Projects each 24D block onto integer-shifted bipolar Golay lattice coset points 2*z + c_golay
    to combine 4096-codeword G_24 symmetry with bounded residual integer shifts.
    """
    codebook = _get_golay_bipolar(x.device)  # (4096, 24) in {-1, +1}^24
    flat = x.reshape(-1, 24)
    # Closest bipolar Golay vertex c in {-1, +1}^24 via max dot product
    idx = torch.argmax(torch.matmul(flat, codebook.t()), dim=-1)
    c = codebook[idx]
    # Even-integer Construction-B refinement around the Golay coset: x approx c + 2 * z, z in Z^24
    z = torch.round((flat - c) * 0.5)
    # Enforce even sum of z (Construction-B condition sum(z) == 0 mod 2)
    s = z.sum(dim=-1, keepdim=True).to(torch.int64)
    odd = (s & 1) != 0
    if odd.any():
        target = (flat - c) * 0.5
        worst_idx = torch.argmax(torch.abs(target - z), dim=-1, keepdim=True)
        tw = torch.gather(target, -1, worst_idx)
        zw = torch.gather(z, -1, worst_idx)
        z_fix = z.scatter(-1, worst_idx, zw + torch.where(tw >= zw, 1.0, -1.0))
        z = torch.where(odd.expand_as(z), z_fix, z)
    return (c + 2.0 * z).reshape_as(x)


_LEECH24_LIB = None


def try_load_leech24_avx512_lib():
    """Loads prebuilt csrc/avx512/libleech24_polytope_avx512.so if present."""
    global _LEECH24_LIB
    if _LEECH24_LIB is not None:
        return _LEECH24_LIB
    import ctypes
    from pathlib import Path

    so_path = Path(__file__).resolve().parent.parent / "csrc" / "avx512" / "libleech24_polytope_avx512.so"
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    _LEECH24_LIB = lib
    return lib


class Leech24PolytopeLinear(nn.Module):
    """Linear operator quantized onto 24D Construction-B Golay/Leech blocks."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.padded_in = ((in_features + 23) // 24) * 24
        self.num_blocks = self.padded_in // 24

        self.register_buffer("leech_points", torch.zeros(out_features, self.num_blocks, 24, dtype=torch.float32))
        self.block_scale = nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32))
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def reconstruct_weight(self) -> torch.Tensor:
        w = (self.leech_points * self.block_scale).reshape(self.out_features, self.padded_in)[:, : self.in_features]
        return w * self.scale_h.unsqueeze(1) * self.scale_g.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and x.device.type == "cpu" and x.ndim == 2 and x.shape[0] == 1:
            lib = try_load_leech24_avx512_lib()
            if lib is not None:
                import ctypes
                import numpy as np

                if not hasattr(lib, "_weft_inited"):
                    lib.leech24_polytope_gemv_f32_c.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ]
                    lib._weft_inited = True
                x_np = np.ascontiguousarray(x.detach().numpy(), dtype=np.float32)
                pts = np.ascontiguousarray(self.leech_points.detach().numpy(), dtype=np.float32)
                bs = np.ascontiguousarray(self.block_scale.detach().numpy(), dtype=np.float32)
                sh = np.ascontiguousarray(self.scale_h.detach().numpy(), dtype=np.float32)
                sg = np.ascontiguousarray(self.scale_g.detach().numpy(), dtype=np.float32)
                b_ptr = (
                    np.ascontiguousarray(self.bias.detach().numpy(), dtype=np.float32).ctypes.data
                    if self.bias is not None
                    else 0
                )
                y_np = np.empty((1, self.out_features), dtype=np.float32)
                lib.leech24_polytope_gemv_f32_c(
                    x_np.ctypes.data, pts.ctypes.data, bs.ctypes.data,
                    sh.ctypes.data, sg.ctypes.data, b_ptr,
                    y_np.ctypes.data, self.out_features, self.in_features,
                )
                return torch.from_numpy(y_np).to(dtype=x.dtype)
        w = self.reconstruct_weight().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


@torch.no_grad()
def quantize_linear_leech24(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    lattice_gain: float = 2.0,
) -> Leech24PolytopeLinear:
    m, n = W.shape
    layer = Leech24PolytopeLinear(in_features=n, out_features=m, bias=bias is not None).to(W.device)
    wf = W.float()

    if hessian_diag is not None:
        sal = torch.sqrt(torch.abs(hessian_diag).clamp_min(1e-8)).to(W.device)
        sal = sal / sal.mean().clamp_min(1e-8)
    else:
        sal = torch.ones(n, device=W.device, dtype=torch.float32)

    w_metric = wf * sal.unsqueeze(0)
    if layer.padded_in > n:
        w_pad = torch.cat([w_metric, torch.zeros(m, layer.padded_in - n, device=W.device)], dim=1)
    else:
        w_pad = w_metric

    blocks = w_pad.view(m, layer.num_blocks, 24)
    b_scale = blocks.norm(dim=-1, keepdim=True).clamp_min(1e-6) / (4.9 * lattice_gain)
    q_blocks = nearest_golay_leech24(blocks / b_scale)
    layer.leech_points.copy_(q_blocks)
    layer.block_scale.copy_(b_scale)
    layer.scale_g.data.copy_(1.0 / sal)

    w_raw = (q_blocks * b_scale).reshape(m, layer.padded_in)[:, :n] * layer.scale_g.data.unsqueeze(0)
    h_opt = (wf * w_raw).sum(dim=1) / (w_raw * w_raw).sum(dim=1).clamp_min(1e-12)
    layer.scale_h.data.copy_(h_opt)
    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.float().to(W.device))
    return layer
