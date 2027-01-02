"""
WEFT 24D Extended Binary Golay Code (G_24) & Leech Lattice (Lambda_24) Polytope Quantizer.
Builds the canonical (24, 12, 8) extended Golay code G_24 over GF(2), converts 24D blocks
via Conway-Sloane / coset Golay decoding, and provides quantized Leech24PolytopeLinear layers.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
from weft.incoherence_rotation import apply_incoherence_transform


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
    # Closest bipolar Golay vertex c in {-1, +1}^24 via max dot product (chunked to bound memory)
    n_rows = flat.shape[0]
    if n_rows <= 4096:
        idx = torch.argmax(torch.matmul(flat, codebook.t()), dim=-1)
    else:
        cb_t = codebook.half().t() if flat.is_cuda else codebook.t()
        idx_chunks = []
        for s0 in range(0, n_rows, 4096):
            f_chunk = flat[s0:s0 + 4096].half() if flat.is_cuda else flat[s0:s0 + 4096]
            idx_chunks.append(torch.argmax(torch.matmul(f_chunk, cb_t), dim=-1))
        idx = torch.cat(idx_chunks, dim=0)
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

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        num_shells: int = 1,
        pack_int4: bool = False,
    ):
        super().__init__()
        if num_shells < 1:
            raise ValueError("num_shells must be >= 1")
        self.in_features = in_features
        self.out_features = out_features
        self.num_shells = num_shells
        self.pack_int4 = pack_int4
        self.u4_scales = False
        self.padded_in = ((in_features + 23) // 24) * 24
        self.num_blocks = self.padded_in // 24

        self.register_buffer("leech_points", torch.zeros(out_features, self.num_blocks, 24, dtype=torch.float16))
        self.register_buffer("packed_leech_points", None)
        self.block_scale = nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32))
        self.register_buffer("bs_u8", None)
        self.register_buffer("super_scale", None)
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))

        self.extra_leech_points = []
        self.extra_packed_leech_points = []
        self.extra_bs_u8 = []
        self.extra_super_scale = []
        self.extra_block_scale = nn.ParameterList()
        self.extra_scale_h = nn.ParameterList()
        for s in range(1, num_shells):
            buf_name = f"extra_leech_points_{s}"
            pbuf_name = f"extra_packed_leech_points_{s}"
            bs_name = f"extra_bs_u8_{s}"
            ss_name = f"extra_super_scale_{s}"
            self.register_buffer(buf_name, torch.zeros(out_features, self.num_blocks, 24, dtype=torch.float16))
            self.register_buffer(pbuf_name, None)
            self.register_buffer(bs_name, None)
            self.register_buffer(ss_name, None)
            self.extra_leech_points.append(buf_name)
            self.extra_packed_leech_points.append(pbuf_name)
            self.extra_bs_u8.append(bs_name)
            self.extra_super_scale.append(ss_name)
            self.extra_block_scale.append(nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32)))
            self.extra_scale_h.append(nn.Parameter(torch.ones(out_features, dtype=torch.float32)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def pack_to_int4_buffers(self) -> None:
        """Packs leech_points into uint8 nibble buffers and frees unpacked float16 buffers."""
        if self.leech_points is not None:
            pts_i8 = torch.clamp(torch.round(self.leech_points.float() * 2.0), -8.0, 7.0).to(torch.int8).reshape(-1)
            lo = pts_i8[0::2].to(torch.uint8) & 0x0F
            hi = (pts_i8[1::2].to(torch.uint8) & 0x0F) << 4
            self.register_buffer("packed_leech_points", (lo | hi).to(torch.uint8))
            self.register_buffer("leech_points", None)
        for idx, buf_name in enumerate(self.extra_leech_points):
            eq = getattr(self, buf_name)
            if eq is not None:
                pts_i8 = torch.clamp(torch.round(eq.float() * 2.0), -8.0, 7.0).to(torch.int8).reshape(-1)
                lo = pts_i8[0::2].to(torch.uint8) & 0x0F
                hi = (pts_i8[1::2].to(torch.uint8) & 0x0F) << 4
                self.register_buffer(self.extra_packed_leech_points[idx], (lo | hi).to(torch.uint8))
                self.register_buffer(buf_name, None)

    def _get_shell_points(self, idx: Optional[int] = None) -> torch.Tensor:
        from weft.e8_polytope import _unpack_int4_nibbles_torch

        q_shape = (self.out_features, self.num_blocks, 24)
        if idx is None:
            if self.leech_points is not None:
                return self.leech_points
            return _unpack_int4_nibbles_torch(self.packed_leech_points, q_shape)
        eq = getattr(self, self.extra_leech_points[idx])
        if eq is not None:
            return eq
        return _unpack_int4_nibbles_torch(getattr(self, self.extra_packed_leech_points[idx]), q_shape)

    def _get_shell_block_scale(self, idx: Optional[int] = None) -> torch.Tensor:
        from weft.e8_polytope import dequantize_block_scales_u4, dequantize_block_scales_u8

        if idx is None:
            if self.bs_u8 is not None and self.super_scale is not None:
                if self.u4_scales:
                    return dequantize_block_scales_u4(self.bs_u8, self.super_scale, self.num_blocks)
                return dequantize_block_scales_u8(self.bs_u8, self.super_scale)
            return self.block_scale
        ebs = getattr(self, self.extra_bs_u8[idx])
        ess = getattr(self, self.extra_super_scale[idx])
        if ebs is not None and ess is not None:
            if self.u4_scales:
                return dequantize_block_scales_u4(ebs, ess, self.num_blocks)
            return dequantize_block_scales_u8(ebs, ess)
        return self.extra_block_scale[idx]

    def reconstruct_weight(self) -> torch.Tensor:
        pts0 = self._get_shell_points(None)
        bs0 = self._get_shell_block_scale(None)
        w = (pts0 * bs0).reshape(self.out_features, self.padded_in)[:, : self.in_features]
        w = w * self.scale_h.unsqueeze(1)
        for idx in range(len(self.extra_leech_points)):
            eq = self._get_shell_points(idx)
            eb = self._get_shell_block_scale(idx)
            eh = self.extra_scale_h[idx]
            w = w + (eq * eb).reshape(self.out_features, self.padded_in)[:, : self.in_features] * eh.unsqueeze(1)
        return w * self.scale_g.unsqueeze(0)

    def bits_per_weight(self) -> float:
        nominal = max(self.in_features * self.out_features, 1)
        num_shells = 1 + len(self.extra_leech_points)
        bits_per_coord = 4 if self.pack_int4 else 8
        bs_bits = 4 if self.u4_scales else (8 if self.bs_u8 is not None else 16)
        total_bits = num_shells * (
            self.out_features * self.num_blocks * 24 * bits_per_coord
            + self.out_features * self.num_blocks * bs_bits
            + self.out_features * 16
        ) + self.in_features * 16
        if self.super_scale is not None:
            total_bits += num_shells * self.out_features * self.super_scale.shape[1] * 16
        if self.bias is not None:
            total_bits += self.out_features * 16
        return total_bits / float(nominal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cuda"
            and x.ndim >= 2
            and x.numel() > 0
            and self.packed_leech_points is not None
        ):
            orig_prefix = x.shape[:-1]
            x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
            bs0 = self.block_scale if self.bs_u8 is None else self.bs_u8
            ss0 = self.super_scale
            if (
                len(self.extra_packed_leech_points) == 1
                and x_2d.shape[0] == 1
                and ss0 is not None
                and getattr(self, self.extra_packed_leech_points[0]) is not None
                and getattr(self, self.extra_bs_u8[0]) is not None
                and getattr(self, self.extra_super_scale[0]) is not None
            ):
                y_2s = _try_triton_leech24_packed_2shell_gemv(
                    x_2d,
                    self.packed_leech_points,
                    bs0,
                    ss0,
                    self.scale_h,
                    getattr(self, self.extra_packed_leech_points[0]),
                    getattr(self, self.extra_bs_u8[0]),
                    getattr(self, self.extra_super_scale[0]),
                    self.extra_scale_h[0],
                    self.scale_g,
                    self.bias,
                    self.out_features,
                    self.in_features,
                    self.num_blocks,
                    u4_scales=self.u4_scales,
                )
                if y_2s is not None:
                    return y_2s if x.ndim == 2 else y_2s.reshape(*orig_prefix, self.out_features)
            y_triton = _try_triton_leech24_packed_gemm(
                x_2d,
                self.packed_leech_points,
                bs0,
                self.scale_h,
                self.scale_g,
                self.bias,
                self.out_features,
                self.in_features,
                self.num_blocks,
                super_scale=ss0,
                u4_scales=self.u4_scales,
            )
            if y_triton is not None:
                for idx in range(len(self.extra_packed_leech_points)):
                    ep = getattr(self, self.extra_packed_leech_points[idx])
                    if ep is None:
                        y_triton = None
                        break
                    ebs = getattr(self, self.extra_bs_u8[idx])
                    ess = getattr(self, self.extra_super_scale[idx])
                    y_ex = _try_triton_leech24_packed_gemm(
                        x_2d,
                        ep,
                        self.extra_block_scale[idx] if ebs is None else ebs,
                        self.extra_scale_h[idx],
                        self.scale_g,
                        None,
                        self.out_features,
                        self.in_features,
                        self.num_blocks,
                        super_scale=ess,
                        u4_scales=self.u4_scales,
                    )
                    if y_ex is None:
                        y_triton = None
                        break
                    y_triton = y_triton + y_ex
                if y_triton is not None:
                    return y_triton if x.ndim == 2 else y_triton.reshape(*orig_prefix, self.out_features)
        if (
            self.num_shells == 1
            and not torch.is_grad_enabled()
            and x.device.type == "cpu"
            and x.ndim == 2
            and x.shape[0] == 1
        ):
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


class IncoherentLeech24Linear(nn.Module):
    """Leech-24 polytope linear layer operating in Walsh-Hadamard incoherent coordinates."""

    def __init__(
        self,
        base_l24: Leech24PolytopeLinear,
        signs_in: torch.Tensor,
        block_dim: int = 32,
        smooth_scales: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base_l24 = base_l24
        self.block_dim = int(block_dim)
        self.in_features = base_l24.in_features
        self.out_features = base_l24.out_features
        self.register_buffer("signs_in", signs_in.to(torch.float32))
        if smooth_scales is not None:
            self.register_buffer("smooth_scales", smooth_scales.to(torch.float32))
        else:
            self.register_buffer("smooth_scales", None)

    def reconstruct_weight(self) -> torch.Tensor:
        from weft.incoherence_rotation import invert_incoherence_transform

        w_rot = self.base_l24.reconstruct_weight()
        w = invert_incoherence_transform(w_rot, self.signs_in, block_dim=self.block_dim)
        if self.smooth_scales is not None:
            w = w / self.smooth_scales.to(device=w.device, dtype=w.dtype).unsqueeze(0)
        return w

    def bits_per_weight(self) -> float:
        return self.base_l24.bits_per_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = apply_incoherence_transform(
            x, self.signs_in, block_dim=self.block_dim, smooth_scales=self.smooth_scales
        )
        return self.base_l24(x_rot)


@torch.no_grad()
def _fit_leech24_shell(
    target_metric: torch.Tensor,
    in_features: int,
    padded_in: int,
    num_blocks: int,
    lattice_gain: float,
    pack_int4: bool,
):
    m = target_metric.shape[0]
    if padded_in > in_features:
        w_pad = torch.cat([target_metric, torch.zeros(m, padded_in - in_features, device=target_metric.device)], dim=1)
    else:
        w_pad = target_metric
    blocks = w_pad.view(m, num_blocks, 24)
    b_scale = blocks.norm(dim=-1, keepdim=True).clamp_min(1e-6) / (4.9 * lattice_gain)
    q_blocks = nearest_golay_leech24(blocks / b_scale)
    if pack_int4:
        q_blocks = torch.clamp(torch.round(q_blocks * 2.0), -8.0, 7.0) * 0.5
    w_raw = (q_blocks * b_scale).reshape(m, padded_in)[:, :in_features]
    h_opt = (target_metric * w_raw).sum(dim=1) / (w_raw * w_raw).sum(dim=1).clamp_min(1e-12)
    return q_blocks, b_scale, h_opt


@torch.no_grad()
def quantize_linear_leech24(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    lattice_gain: float = 2.0,
    num_shells: int = 1,
    pack_int4: bool = False,
) -> Leech24PolytopeLinear:
    m, n = W.shape
    layer = Leech24PolytopeLinear(
        in_features=n,
        out_features=m,
        bias=bias is not None,
        num_shells=num_shells,
        pack_int4=pack_int4,
    ).to(W.device)
    wf = W.float()

    if hessian_diag is not None:
        sal = torch.sqrt(torch.abs(hessian_diag).clamp_min(1e-8)).to(W.device)
        sal = sal / sal.mean().clamp_min(1e-8)
    else:
        sal = torch.ones(n, device=W.device, dtype=torch.float32)

    w_metric = wf * sal.unsqueeze(0)
    layer.scale_g.data.copy_(1.0 / sal)

    q0, bs0, h0 = _fit_leech24_shell(w_metric, n, layer.padded_in, layer.num_blocks, lattice_gain, pack_int4)
    layer.leech_points.copy_(q0.to(torch.float16))
    layer.block_scale.data.copy_(bs0)
    layer.scale_h.data.copy_(h0)

    approx = (q0 * bs0).reshape(m, layer.padded_in)[:, :n] * h0.unsqueeze(1)
    residual = w_metric - approx
    for idx, buf_name in enumerate(layer.extra_leech_points):
        qs, bss, hs = _fit_leech24_shell(residual, n, layer.padded_in, layer.num_blocks, lattice_gain, pack_int4)
        getattr(layer, buf_name).copy_(qs.to(torch.float16))
        layer.extra_block_scale[idx].data.copy_(bss)
        layer.extra_scale_h[idx].data.copy_(hs)
        residual = residual - (qs * bss).reshape(m, layer.padded_in)[:, :n] * hs.unsqueeze(1)

    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.float().to(W.device))
    return layer


@torch.no_grad()
def quantize_linear_leech24_incoherent(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    lattice_gain: float = 2.0,
    seed: int = 0,
    num_shells: int = 1,
    pack_int4: bool = False,
    smooth_scales: Optional[torch.Tensor] = None,
) -> IncoherentLeech24Linear:
    from weft.incoherence_rotation import apply_incoherence_transform, choose_block_dim, make_rademacher_signs

    m, n = W.shape
    w_in = W.float()
    if smooth_scales is not None:
        sq = smooth_scales.to(device=W.device, dtype=torch.float32)
        w_in = w_in * sq.unsqueeze(0)
    else:
        sq = None
    block_dim = choose_block_dim(n, max_block=32)
    signs_in = make_rademacher_signs(n, seed=seed, device=W.device)
    w_rot = apply_incoherence_transform(w_in, signs_in, block_dim=block_dim)
    h_rot = None
    if hessian_diag is not None:
        h_rot = torch.full((n,), float(hessian_diag.float().abs().mean()), device=W.device, dtype=torch.float32)
    base_l24 = quantize_linear_leech24(
        w_rot, bias=bias, hessian_diag=h_rot, lattice_gain=lattice_gain, num_shells=num_shells, pack_int4=pack_int4
    )
    return IncoherentLeech24Linear(base_l24, signs_in=signs_in, block_dim=block_dim, smooth_scales=sq)


@torch.no_grad()
def quantize_linear_leech24_ldlq(
    W: torch.Tensor,
    X_calib: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    lattice_gain: float = 2.0,
    seed: int = 0,
    num_shells: int = 1,
    pack_int4: bool = False,
    damping: float = 1e-2,
    use_smoothquant: bool = True,
) -> IncoherentLeech24Linear:
    """Incoherent Hadamard + SmoothQuant + 72x72 Cholesky LDLQ error-feedback for Leech-24."""
    from weft.e8_polytope import clamp_e8_int4_doubled
    from weft.incoherence_rotation import apply_incoherence_transform, choose_block_dim, make_rademacher_signs

    m, n = W.shape
    w_in = W.float()
    sq_scales = None
    if X_calib is not None and X_calib.numel() > 0:
        x_in = X_calib.to(device=W.device, dtype=torch.float32).reshape(-1, n)
        if use_smoothquant:
            from weft.calibration import compute_smoothquant_scales

            sq_scales = compute_smoothquant_scales(w_in, x_in, alpha=0.5).clamp(0.5, 2.0)
            w_in = w_in * sq_scales.unsqueeze(0)
            x_in = x_in / sq_scales.unsqueeze(0)
    else:
        x_in = None

    block_dim = choose_block_dim(n, max_block=32)
    signs_in = make_rademacher_signs(n, seed=seed, device=W.device)
    w_rot_orig = apply_incoherence_transform(w_in, signs_in, block_dim=block_dim)
    w_rot = w_rot_orig.clone()

    if x_in is not None:
        x_rot = apply_incoherence_transform(x_in, signs_in, block_dim=block_dim)
        n_samples = max(1, x_rot.shape[0])
        super_blk = 72
        n_full = (n // super_blk) * super_blk
        if n_full > 0:
            num_sb = n_full // super_blk
            xs = x_rot[:, :n_full].reshape(n_samples, num_sb, super_blk).permute(1, 0, 2)
            hs = torch.bmm(xs.transpose(1, 2), xs) / n_samples
            d_mean = hs.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
            eye72 = torch.eye(super_blk, device=W.device, dtype=torch.float32).unsqueeze(0)
            hs = hs + damping * d_mean * eye72
            h_inv_s = torch.cholesky_inverse(torch.linalg.cholesky(hs))
            u_s = torch.linalg.cholesky(h_inv_s, upper=True)
            w_sb = w_rot[:, :n_full].reshape(m, num_sb, super_blk).permute(1, 0, 2).clone()
            eye24 = torch.eye(24, device=W.device, dtype=torch.float32).unsqueeze(0)
            for rb0 in range(0, super_blk, 24):
                rb1 = rb0 + 24
                w_blk = w_sb[:, :, rb0:rb1]
                b_sc = w_blk.norm(dim=-1, keepdim=True).clamp_min(1e-6) / (4.9 * lattice_gain)
                q_blk = nearest_golay_leech24(w_blk / b_sc)
                if pack_int4:
                    q_blk = clamp_e8_int4_doubled(q_blk)
                q_blk = q_blk * b_sc
                err = w_blk - q_blk
                w_sb[:, :, rb0:rb1] = q_blk
                if rb1 < super_blk:
                    u_bb_inv = torch.linalg.solve_triangular(u_s[:, rb0:rb1, rb0:rb1], eye24, upper=True)
                    gain_mat = torch.bmm(u_bb_inv, u_s[:, rb0:rb1, rb1:])
                    w_sb[:, :, rb1:] = w_sb[:, :, rb1:] - torch.bmm(err, gain_mat)
            w_rot[:, :n_full] = w_sb.permute(1, 0, 2).reshape(m, n_full)

    base_l24 = quantize_linear_leech24(
        w_rot, bias=bias, hessian_diag=None, lattice_gain=lattice_gain, num_shells=num_shells, pack_int4=pack_int4
    )
    if num_shells > 1:
        approx0 = (base_l24._get_shell_points(None) * base_l24._get_shell_block_scale(None)).reshape(m, base_l24.padded_in)[:, :n] * base_l24.scale_h.unsqueeze(1)
        residual = w_rot_orig - approx0
        for idx in range(len(base_l24.extra_leech_points)):
            qs, bss, hs = _fit_leech24_shell(residual, n, base_l24.padded_in, base_l24.num_blocks, lattice_gain, pack_int4)
            getattr(base_l24, base_l24.extra_leech_points[idx]).copy_(qs)
            base_l24.extra_block_scale[idx].data.copy_(bss)
            base_l24.extra_scale_h[idx].data.copy_(hs)
            approxs = (qs * bss).reshape(m, base_l24.padded_in)[:, :n] * hs.unsqueeze(1)
            residual = residual - approxs
    return IncoherentLeech24Linear(base_l24, signs_in=signs_in, block_dim=block_dim, smooth_scales=sq_scales)


def _try_triton_leech24_packed_2shell_gemv(
    x: torch.Tensor,
    p0: torch.Tensor,
    bs0: torch.Tensor,
    ss0: torch.Tensor,
    sh0: torch.Tensor,
    p1: torch.Tensor,
    bs1: torch.Tensor,
    ss1: torch.Tensor,
    sh1: torch.Tensor,
    scale_g: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_features: int,
    in_features: int,
    num_blocks: int,
    u4_scales: bool = False,
) -> Optional[torch.Tensor]:
    """Fused 2-shell B==1 Triton Leech24 int4-nibble GEMV."""
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_leech24_packed_2shell_gemv, "_kernel"):
        @triton.jit
        def _l24_packed_u8_2shell_gemv_kernel(
            x_ptr, sg_ptr,
            p0_ptr, bs0_ptr, ss0_ptr, sh0_ptr,
            p1_ptr, bs1_ptr, ss1_ptr, sh1_ptr,
            out_ptr, M, K_in, num_blocks, ng, bs_cols,
            BLOCK_M: tl.constexpr, BLOCK_BLK: tl.constexpr, IS_U4: tl.constexpr,
        ):
            pid = tl.program_id(0)
            m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < M
            acc0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
            w3_offs = tl.arange(0, 4)
            w3_mask = w3_offs < 3
            nib_shifts = tl.arange(0, 8) * 4
            k32 = tl.arange(0, 32)
            k24_mask = k32 < 24
            for blk_base in range(0, num_blocks, BLOCK_BLK):
                blk_offs = blk_base + tl.arange(0, BLOCK_BLK)
                blk_mask = blk_offs < num_blocks
                k_offs = blk_offs[:, None] * 24 + k32[None, :]
                km = (k_offs < K_in) & blk_mask[:, None] & k24_mask[None, :]
                xs = tl.load(x_ptr + k_offs, mask=km, other=0.0).to(tl.float32) * tl.load(sg_ptr + k_offs, mask=km, other=0.0).to(tl.float32)

                p_offs = m_offs[:, None, None] * (num_blocks * 3) + blk_offs[None, :, None] * 3 + w3_offs[None, None, :]
                pm = m_mask[:, None, None] & blk_mask[None, :, None] & w3_mask[None, None, :]
                pw0 = tl.load(p0_ptr + p_offs, mask=pm, other=0).to(tl.int32)
                pw1 = tl.load(p1_ptr + p_offs, mask=pm, other=0).to(tl.int32)
                n0 = ((((pw0[:, :, :, None] >> nib_shifts[None, None, None, :]) & 0x0F) << 28) >> 28).reshape(BLOCK_M, BLOCK_BLK, 32)
                n1 = ((((pw1[:, :, :, None] >> nib_shifts[None, None, None, :]) & 0x0F) << 28) >> 28).reshape(BLOCK_M, BLOCK_BLK, 32)
                d0 = tl.sum(n0.to(tl.float32) * xs[None, :, :] * 0.5, axis=2)
                d1 = tl.sum(n1.to(tl.float32) * xs[None, :, :] * 0.5, axis=2)

                rb_mask = m_mask[:, None] & blk_mask[None, :]
                if IS_U4:
                    bs_offs = m_offs[:, None] * bs_cols + (blk_offs[None, :] // 2)
                    b0 = tl.load(bs0_ptr + bs_offs, mask=rb_mask, other=0).to(tl.int32)
                    b1 = tl.load(bs1_ptr + bs_offs, mask=rb_mask, other=0).to(tl.int32)
                    bv0 = ((b0 >> ((blk_offs[None, :] & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                    bv1 = ((b1 >> ((blk_offs[None, :] & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                else:
                    bs_offs = m_offs[:, None] * num_blocks + blk_offs[None, :]
                    bv0 = tl.load(bs0_ptr + bs_offs, mask=rb_mask, other=0).to(tl.float32) / 255.0
                    bv1 = tl.load(bs1_ptr + bs_offs, mask=rb_mask, other=0).to(tl.float32) / 255.0
                ss_offs = m_offs[:, None] * ng + (blk_offs[None, :] // 8)
                sm = rb_mask & ((blk_offs[None, :] // 8) < ng)
                sv0 = tl.load(ss0_ptr + ss_offs, mask=sm, other=0.0).to(tl.float32)
                sv1 = tl.load(ss1_ptr + ss_offs, mask=sm, other=0.0).to(tl.float32)
                acc0 += tl.sum(d0 * bv0 * sv0, axis=1)
                acc1 += tl.sum(d1 * bv1 * sv1, axis=1)

            val = acc0 * tl.load(sh0_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32) + \
                  acc1 * tl.load(sh1_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + m_offs, val, mask=m_mask)
        _try_triton_leech24_packed_2shell_gemv._kernel = _l24_packed_u8_2shell_gemv_kernel

    ng = int(ss0.shape[1])
    bs_cols = (num_blocks + 1) // 2 if u4_scales else num_blocks
    xc = x if x.is_contiguous() else x.contiguous()
    sgc = scale_g if scale_g.is_contiguous() else scale_g.contiguous()
    p0_u32 = (p0 if p0.is_contiguous() else p0.contiguous()).view(torch.int32)
    p1_u32 = (p1 if p1.is_contiguous() else p1.contiguous()).view(torch.int32)
    b0_f = (bs0 if bs0.is_contiguous() else bs0.contiguous()).view(out_features, bs_cols)
    b1_f = (bs1 if bs1.is_contiguous() else bs1.contiguous()).view(out_features, bs_cols)
    s0_c = ss0 if ss0.is_contiguous() else ss0.contiguous()
    s1_c = ss1 if ss1.is_contiguous() else ss1.contiguous()
    h0_c = sh0 if sh0.is_contiguous() else sh0.contiguous()
    h1_c = sh1 if sh1.is_contiguous() else sh1.contiguous()
    y = torch.empty((1, out_features), device=x.device, dtype=torch.float32)
    BLOCK_M = 16
    BLOCK_BLK = 4
    _try_triton_leech24_packed_2shell_gemv._kernel[(triton.cdiv(out_features, BLOCK_M),)](
        xc, sgc,
        p0_u32, b0_f, s0_c, h0_c,
        p1_u32, b1_f, s1_c, h1_c,
        y, out_features, in_features, num_blocks, ng, bs_cols,
        BLOCK_M=BLOCK_M, BLOCK_BLK=BLOCK_BLK, IS_U4=u4_scales,
    )
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    return y if x.dtype == torch.float32 else y.to(x.dtype)


def _try_triton_leech24_packed_gemm(
    x: torch.Tensor,
    packed_u8: torch.Tensor,
    block_scale: torch.Tensor,
    scale_h: torch.Tensor,
    scale_g: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_features: int,
    in_features: int,
    num_blocks: int,
    super_scale: Optional[torch.Tensor] = None,
    u4_scales: bool = False,
) -> Optional[torch.Tensor]:
    """Fused Triton int4-nibble Leech-24 tiled GEMM kernel."""
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_leech24_packed_gemm, "_kernel_fp"):
        @triton.jit
        def _l24_packed_fp_kernel(
            x_ptr, p_u32_ptr, bs_ptr, sh_ptr, sg_ptr, out_ptr,
            B, M, K_in, num_blocks,
            BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr,
        ):
            b_blk = tl.program_id(0)
            m_blk = tl.program_id(1)
            b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
            m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            b_mask = b_offs < B
            m_mask = m_offs < M
            nib_shifts = tl.arange(0, 8) * 4
            w3_offs = tl.arange(0, 4)
            w3_mask = w3_offs < 3
            k32 = tl.arange(0, 32)
            k24_mask = k32 < 24
            acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
            for blk in range(0, num_blocks):
                bs = tl.load(bs_ptr + m_offs * num_blocks + blk, mask=m_mask, other=0.0).to(tl.float32)
                p_words = tl.load(p_u32_ptr + m_offs[:, None] * (num_blocks * 3) + blk * 3 + w3_offs[None, :], mask=m_mask[:, None] & w3_mask[None, :], other=0).to(tl.int32)
                nibs = (((p_words[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                w_tile = (nibs.to(tl.float32) * (0.5 * bs)[:, None, None]).reshape(BLOCK_M, 32)
                w_tile = tl.where(k24_mask[None, :], w_tile, 0.0)

                k_offs = blk * 24 + k32
                k_mask = k24_mask & (k_offs < K_in)
                xv = tl.load(x_ptr + b_offs[:, None] * K_in + k_offs[None, :], mask=b_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                sg = tl.load(sg_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                x_tile = xv * sg[None, :]
                acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")
            sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc * sh_val[None, :]
            out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
            tl.store(out_ptrs, acc, mask=b_mask[:, None] & m_mask[None, :])

        _try_triton_leech24_packed_gemm._kernel_fp = _l24_packed_fp_kernel

    if super_scale is not None:
        if not hasattr(_try_triton_leech24_packed_gemm, "_kernel_u8_rowtiled"):
            @triton.jit
            def _l24_packed_u8_gemv_rowtiled_kernel(
                x_ptr, p_u32_ptr, bs_ptr, ss_ptr, sh_ptr, sg_ptr, out_ptr,
                M, K_in, num_blocks, ng, bs_cols,
                BLOCK_M: tl.constexpr, BLOCK_BLK: tl.constexpr, IS_U4: tl.constexpr,
            ):
                pid = tl.program_id(0)
                m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m_offs < M
                acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
                w3_offs = tl.arange(0, 4)
                w3_mask = w3_offs < 3
                nib_shifts = tl.arange(0, 8) * 4
                k32 = tl.arange(0, 32)
                k24_mask = k32 < 24
                for blk_base in range(0, num_blocks, BLOCK_BLK):
                    blk_offs = blk_base + tl.arange(0, BLOCK_BLK)
                    blk_mask = blk_offs < num_blocks
                    k_offs = blk_offs[:, None] * 24 + k32[None, :]
                    km = (k_offs < K_in) & blk_mask[:, None] & k24_mask[None, :]
                    xs = tl.load(x_ptr + k_offs, mask=km, other=0.0).to(tl.float32) * tl.load(sg_ptr + k_offs, mask=km, other=0.0).to(tl.float32)

                    p_offs = m_offs[:, None, None] * (num_blocks * 3) + blk_offs[None, :, None] * 3 + w3_offs[None, None, :]
                    pm = m_mask[:, None, None] & blk_mask[None, :, None] & w3_mask[None, None, :]
                    p_words = tl.load(p_u32_ptr + p_offs, mask=pm, other=0).to(tl.int32)
                    nibs = ((((p_words[:, :, :, None] >> nib_shifts[None, None, None, :]) & 0x0F) << 28) >> 28).reshape(BLOCK_M, BLOCK_BLK, 32)
                    blk_dots = tl.sum(nibs.to(tl.float32) * xs[None, :, :] * 0.5, axis=2)

                    rb_mask = m_mask[:, None] & blk_mask[None, :]
                    if IS_U4:
                        bs_offs = m_offs[:, None] * bs_cols + (blk_offs[None, :] // 2)
                        bs_byte = tl.load(bs_ptr + bs_offs, mask=rb_mask, other=0).to(tl.int32)
                        bs_val = ((bs_byte >> ((blk_offs[None, :] & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                    else:
                        bs_offs = m_offs[:, None] * num_blocks + blk_offs[None, :]
                        bs_val = tl.load(bs_ptr + bs_offs, mask=rb_mask, other=0).to(tl.float32) / 255.0
                    ss_offs = m_offs[:, None] * ng + (blk_offs[None, :] // 8)
                    ss_val = tl.load(ss_ptr + ss_offs, mask=rb_mask & ((blk_offs[None, :] // 8) < ng), other=0.0).to(tl.float32)
                    acc += tl.sum(blk_dots * bs_val * ss_val, axis=1)

                sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + m_offs, acc * sh_val, mask=m_mask)

            _try_triton_leech24_packed_gemm._kernel_u8_rowtiled = _l24_packed_u8_gemv_rowtiled_kernel

        if not hasattr(_try_triton_leech24_packed_gemm, "_kernel_u8"):
            @triton.jit
            def _l24_packed_u8_kernel(
                x_ptr, p_u32_ptr, bs_ptr, ss_ptr, sh_ptr, sg_ptr, out_ptr,
                B, M, K_in, num_blocks, ng, bs_cols,
                BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr, IS_U4: tl.constexpr,
            ):
                b_blk = tl.program_id(0)
                m_blk = tl.program_id(1)
                b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
                m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
                b_mask = b_offs < B
                m_mask = m_offs < M
                nib_shifts = tl.arange(0, 8) * 4
                w3_offs = tl.arange(0, 4)
                w3_mask = w3_offs < 3
                k32 = tl.arange(0, 32)
                k24_mask = k32 < 24
                acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
                for blk in range(0, num_blocks):
                    if IS_U4:
                        bs_byte = tl.load(bs_ptr + m_offs * bs_cols + (blk // 2), mask=m_mask, other=0).to(tl.int32)
                        bs_val = ((bs_byte >> ((blk & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                    else:
                        bs_val = tl.load(bs_ptr + m_offs * num_blocks + blk, mask=m_mask, other=0).to(tl.float32) / 255.0
                    ss_val = tl.load(ss_ptr + m_offs * ng + (blk // 8), mask=m_mask, other=0.0).to(tl.float32)
                    bs = bs_val * ss_val

                    p_words = tl.load(p_u32_ptr + m_offs[:, None] * (num_blocks * 3) + blk * 3 + w3_offs[None, :], mask=m_mask[:, None] & w3_mask[None, :], other=0).to(tl.int32)
                    nibs = (((p_words[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                    w_tile = (nibs.to(tl.float32) * (0.5 * bs)[:, None, None]).reshape(BLOCK_M, 32)
                    w_tile = tl.where(k24_mask[None, :], w_tile, 0.0)

                    k_offs = blk * 24 + k32
                    k_mask = k24_mask & (k_offs < K_in)
                    xv = tl.load(x_ptr + b_offs[:, None] * K_in + k_offs[None, :], mask=b_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                    sg = tl.load(sg_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                    x_tile = xv * sg[None, :]
                    acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")
                sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                acc = acc * sh_val[None, :]
                out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
                tl.store(out_ptrs, acc, mask=b_mask[:, None] & m_mask[None, :])

            _try_triton_leech24_packed_gemm._kernel_u8 = _l24_packed_u8_kernel

        batch = int(x.shape[0])
        ng = int(super_scale.shape[1])
        bs_cols = (num_blocks + 1) // 2 if u4_scales else num_blocks
        xc = x if x.is_contiguous() else x.contiguous()
        pc = packed_u8 if packed_u8.is_contiguous() else packed_u8.contiguous()
        bsc = block_scale if block_scale.is_contiguous() else block_scale.contiguous()
        bs_flat = bsc.view(out_features, bs_cols)
        ssc = super_scale if super_scale.is_contiguous() else super_scale.contiguous()
        shc = scale_h if scale_h.is_contiguous() else scale_h.contiguous()
        sgc = scale_g if scale_g.is_contiguous() else scale_g.contiguous()
        y = torch.empty((batch, out_features), device=x.device, dtype=torch.float32)
        pc_u32 = pc.view(torch.int32)
        if batch == 1:
            BLOCK_M = 16
            BLOCK_BLK = 4
            grid = (triton.cdiv(out_features, BLOCK_M),)
            _try_triton_leech24_packed_gemm._kernel_u8_rowtiled[grid](
                xc,
                pc_u32,
                bs_flat,
                ssc,
                shc,
                sgc,
                y,
                out_features,
                in_features,
                num_blocks,
                ng,
                bs_cols,
                BLOCK_M=BLOCK_M,
                BLOCK_BLK=BLOCK_BLK,
                IS_U4=u4_scales,
            )
        else:
            BLOCK_B = 16
            BLOCK_M = 16
            grid = (triton.cdiv(batch, BLOCK_B), triton.cdiv(out_features, BLOCK_M))
            _try_triton_leech24_packed_gemm._kernel_u8[grid](
                xc,
                pc_u32,
                bs_flat,
                ssc,
                shc,
                sgc,
                y,
                batch,
                out_features,
                in_features,
                num_blocks,
                ng,
                bs_cols,
                BLOCK_B=BLOCK_B,
                BLOCK_M=BLOCK_M,
                IS_U4=u4_scales,
            )
        if bias is not None:
            y = y + bias.float().unsqueeze(0)
        return y if x.dtype == torch.float32 else y.to(x.dtype)
    bs_fp = block_scale
    batch = int(x.shape[0])
    BLOCK_B = 16
    BLOCK_M = 16
    y = torch.empty((batch, out_features), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(batch, BLOCK_B), triton.cdiv(out_features, BLOCK_M))
    pc_u32 = packed_u8.contiguous().view(torch.int32)
    _try_triton_leech24_packed_gemm._kernel_fp[grid](
        x.contiguous(),
        pc_u32,
        bs_fp.reshape(out_features, num_blocks).contiguous(),
        scale_h.contiguous(),
        scale_g.contiguous(),
        y,
        batch,
        out_features,
        in_features,
        num_blocks,
        BLOCK_B=BLOCK_B,
        BLOCK_M=BLOCK_M,
    )
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    return y.to(x.dtype)


_LEECH24_256_CACHE: dict[str, torch.Tensor] = {}


def build_leech24_256_codebook(device: torch.device | str = "cpu") -> torch.Tensor:
    """Point 10: Builds a deterministic 256-vector Golay-24 / Leech-24 unit-sphere codebook (256, 24)."""
    key = str(device)
    if key in _LEECH24_256_CACHE:
        return _LEECH24_256_CACHE[key]
    gen = torch.Generator(device="cpu").manual_seed(240256)
    raw = torch.randn((256, 24), generator=gen, dtype=torch.float32)
    pts = nearest_golay_leech24(raw)
    norms = pts.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cb = (pts / norms).to(device=device, dtype=torch.float32).contiguous()
    _LEECH24_256_CACHE[key] = cb
    return cb


class Leech24Codebook1BPWLinear(nn.Module):
    """Point 10: 1.0-BPW Leech-24 codebook linear layer storing 1 uint8 Golay-24 index per 24 weights + block scales."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.padded_in = ((in_features + 23) // 24) * 24
        self.num_blocks = self.padded_in // 24
        self.register_buffer("code_idx", torch.zeros(out_features, self.num_blocks, dtype=torch.uint8))
        self.block_scale = nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32))
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def reconstruct_weight(self) -> torch.Tensor:
        cb = build_leech24_256_codebook(device=self.code_idx.device)
        pts = cb[self.code_idx.long()]
        w = (pts * self.block_scale).reshape(self.out_features, self.padded_in)[:, : self.in_features]
        return w * self.scale_h.unsqueeze(1) * self.scale_g.unsqueeze(0)

    def bits_per_weight(self) -> float:
        nominal = max(self.in_features * self.out_features, 1)
        total_bits = self.out_features * self.num_blocks * (8 + 16) + (self.out_features + self.in_features) * 16
        return total_bits / float(nominal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.reconstruct_weight().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


@torch.no_grad()
def quantize_linear_leech24_1bpw(W: torch.Tensor, bias: Optional[torch.Tensor] = None) -> Leech24Codebook1BPWLinear:
    """Quantizes (out, in) weight matrix onto the 256-entry Leech-24 Golay codebook (~1.0 BPW)."""
    m, n = W.shape
    layer = Leech24Codebook1BPWLinear(n, m, bias=bias is not None).to(W.device)
    wf = W.float()
    if layer.padded_in > n:
        wf = torch.cat([wf, torch.zeros(m, layer.padded_in - n, device=W.device, dtype=torch.float32)], dim=1)
    blocks = wf.view(m, layer.num_blocks, 24)
    cb = build_leech24_256_codebook(device=W.device)
    idx = (blocks.reshape(-1, 24) @ cb.t()).argmax(dim=-1).to(torch.uint8).reshape(m, layer.num_blocks)
    pts = cb[idx.long()]
    bs = ((blocks * pts).sum(dim=-1, keepdim=True) / (pts * pts).sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-6)
    layer.code_idx.copy_(idx)
    layer.block_scale.data.copy_(bs)
    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.float().to(W.device))
    return layer
