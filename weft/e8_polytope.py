from __future__ import annotations

from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from weft.incoherence_rotation import (
    apply_incoherence_transform,
    choose_block_dim,
    invert_incoherence_transform,
    make_rademacher_signs,
)


def nearest_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest point in D8 = {z in Z^8 : sum(z) is even}."""
    q = torch.round(x)
    diff = torch.abs(x - q)
    s = q.sum(dim=-1, keepdim=True).to(torch.int64)
    odd_mask = (s & 1) != 0
    if odd_mask.any():
        worst_idx = torch.argmax(diff, dim=-1, keepdim=True)
        x_at_worst = torch.gather(x, -1, worst_idx)
        q_at_worst = torch.gather(q, -1, worst_idx)
        step = torch.where(x_at_worst >= q_at_worst, 1.0, -1.0)
        q_flipped = q.scatter(-1, worst_idx, q_at_worst + step)
        q = torch.where(odd_mask.expand_as(q), q_flipped, q)
    return q


def nearest_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest lattice point in E8 = D8 U (D8 + 0.5)."""
    cand_a = nearest_d8(x)
    cand_b = nearest_d8(x - 0.5) + 0.5
    dist_a = ((x - cand_a) ** 2).sum(dim=-1, keepdim=True)
    dist_b = ((x - cand_b) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(dist_a <= dist_b, cand_a, cand_b)


def clamp_e8_int4_doubled(q_e8: torch.Tensor) -> torch.Tensor:
    """
    Clamps doubled E8 coordinates (2*q in Z^8 or odd^8) into signed INT4 [-8, 7]
    while preserving D8 / D8+0.5 parity and even-sum constraints.
    """
    qi = torch.round(q_e8 * 2.0).to(torch.int64)
    # Odd coset values lie in {...,-7,-5,-3,-1,1,3,5,7}; even coset values lie in {-8,-6,-4,-2,0,2,4,6}
    # Step by 2 inward to stay strictly in [-8, 7] without flipping coset parity!
    while bool((qi < -8).any() or (qi > 7).any()):
        qi = torch.where(qi < -8, qi + 2, qi)
        qi = torch.where(qi > 7, qi - 2, qi)
    # Ensure coordinate sum of q_e8 is even (i.e., sum of 2*q is 0 mod 4)
    rem = qi.sum(dim=-1, keepdim=True) % 4
    fix_mask = rem != 0
    if fix_mask.any():
        # flip coordinate 0 by +/- 2 preserving [-8, 7] and integer/half coset
        c0 = qi[..., 0:1]
        c0_alt = torch.where(c0 + 2 <= 7, c0 + 2, c0 - 2)
        qi_fixed = torch.cat([c0_alt, qi[..., 1:]], dim=-1)
        qi = torch.where(fix_mask.expand_as(qi), qi_fixed, qi)
    return qi.float() * 0.5


def pack_int4_nibbles(q_int8: np.ndarray) -> np.ndarray:
    """Packs flat/2D signed [-8, 7] int8 array (even total elements) into 2-per-byte uint8 nibbles."""
    flat = np.asarray(q_int8, dtype=np.int8).reshape(-1)
    if flat.size % 2 != 0:
        raise ValueError("Total element count must be even to pack int4 nibbles")
    lo = flat[0::2].astype(np.uint8) & 0x0F
    hi = (flat[1::2].astype(np.uint8) & 0x0F) << 4
    return (lo | hi).astype(np.uint8)


def unpack_int4_nibbles(packed_u8: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    """Unpacks 2-per-byte uint8 nibbles back into signed [-8, 7] int8 array of `orig_shape`."""
    p = np.asarray(packed_u8, dtype=np.uint8).reshape(-1)
    lo = (p & 0x0F).astype(np.int8)
    hi = ((p >> 4) & 0x0F).astype(np.int8)
    # Sign-extend 4-bit two's complement
    lo = np.where(lo >= 8, lo - 16, lo).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi).astype(np.int8)
    out = np.empty(p.size * 2, dtype=np.int8)
    out[0::2] = lo
    out[1::2] = hi
    return out.reshape(orig_shape)


def _unpack_int4_nibbles_torch(packed_u8: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Fast PyTorch GPU/CPU two's-complement int4 nibble unpacker returning float16 * 0.5."""
    p = packed_u8.reshape(-1)
    lo = ((p & 0x0F).to(torch.int8) << 4) >> 4
    hi = (((p >> 4) & 0x0F).to(torch.int8) << 4) >> 4
    pairs = torch.stack([lo, hi], dim=-1).reshape(orig_shape)
    return pairs.to(torch.float16) * 0.5


class E8PolytopeLinear(nn.Module):
    """Linear layer whose weights are quantized to block-8D E8 lattice points (single or multi-shell)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        block_size: int = 8,
        num_shells: int = 1,
        pack_int4: bool = False,
    ):
        super().__init__()
        if block_size != 8:
            raise ValueError("E8PolytopeLinear requires block_size=8")
        self.in_features = in_features
        self.out_features = out_features
        self.padded_in = ((in_features + 7) // 8) * 8
        self.num_blocks = self.padded_in // 8
        self.num_shells = num_shells
        self.pack_int4 = pack_int4
        self.u4_scales = False

        # Primary shell buffers (kept directly named e8_points / block_scale / scale_h for C++/container compat)
        self.register_buffer(
            "e8_points",
            torch.zeros(out_features, self.num_blocks, 8, dtype=torch.float16),
        )
        self.register_buffer("packed_e8_points", None)
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))
        self.block_scale = nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32))
        self.register_buffer("bs_u8", None)
        self.register_buffer("super_scale", None)

        # Optional additional residual shells (shell >= 1)
        self.extra_e8_points = []
        self.extra_packed_e8_points = []
        self.extra_bs_u8 = []
        self.extra_super_scale = []
        self.extra_block_scale = nn.ParameterList()
        self.extra_scale_h = nn.ParameterList()
        for s in range(1, num_shells):
            buf_name = f"extra_e8_points_{s}"
            pbuf_name = f"extra_packed_e8_points_{s}"
            bs_name = f"extra_bs_u8_{s}"
            ss_name = f"extra_super_scale_{s}"
            self.register_buffer(buf_name, torch.zeros(out_features, self.num_blocks, 8, dtype=torch.float16))
            self.register_buffer(pbuf_name, None)
            self.register_buffer(bs_name, None)
            self.register_buffer(ss_name, None)
            self.extra_e8_points.append(buf_name)
            self.extra_packed_e8_points.append(pbuf_name)
            self.extra_bs_u8.append(bs_name)
            self.extra_super_scale.append(ss_name)
            self.extra_block_scale.append(nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32)))
            self.extra_scale_h.append(nn.Parameter(torch.ones(out_features, dtype=torch.float32)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def pack_to_int4_buffers(self) -> None:
        """Packs e8_points into uint8 nibble buffers and frees unpacked float16 buffers."""
        if self.e8_points is not None:
            pts_i8 = torch.clamp(torch.round(self.e8_points.float() * 2.0), -8.0, 7.0).to(torch.int8).reshape(-1)
            lo = pts_i8[0::2].to(torch.uint8) & 0x0F
            hi = (pts_i8[1::2].to(torch.uint8) & 0x0F) << 4
            self.register_buffer("packed_e8_points", (lo | hi).to(torch.uint8))
            self.register_buffer("e8_points", None)
        for idx, buf_name in enumerate(self.extra_e8_points):
            eq = getattr(self, buf_name)
            if eq is not None:
                pts_i8 = torch.clamp(torch.round(eq.float() * 2.0), -8.0, 7.0).to(torch.int8).reshape(-1)
                lo = pts_i8[0::2].to(torch.uint8) & 0x0F
                hi = (pts_i8[1::2].to(torch.uint8) & 0x0F) << 4
                self.register_buffer(self.extra_packed_e8_points[idx], (lo | hi).to(torch.uint8))
                self.register_buffer(buf_name, None)

    def _get_shell_points(self, idx: Optional[int] = None) -> torch.Tensor:
        q_shape = (self.out_features, self.num_blocks, 8)
        if idx is None:
            if self.e8_points is not None:
                return self.e8_points
            return _unpack_int4_nibbles_torch(self.packed_e8_points, q_shape)
        eq = getattr(self, self.extra_e8_points[idx])
        if eq is not None:
            return eq
        return _unpack_int4_nibbles_torch(getattr(self, self.extra_packed_e8_points[idx]), q_shape)

    def _get_shell_block_scale(self, idx: Optional[int] = None) -> torch.Tensor:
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
        q_scaled = (pts0 * bs0).reshape(self.out_features, self.padded_in)
        w = q_scaled[:, : self.in_features] * self.scale_h.unsqueeze(1)
        for idx in range(len(self.extra_e8_points)):
            eq = self._get_shell_points(idx)
            eb = self._get_shell_block_scale(idx)
            eh = self.extra_scale_h[idx]
            w = w + (eq * eb).reshape(self.out_features, self.padded_in)[:, : self.in_features] * eh.unsqueeze(1)
        return w * self.scale_g.unsqueeze(0)

    def bits_per_weight(self) -> float:
        nominal = max(self.in_features * self.out_features, 1)
        bits_per_coord = 4 if self.pack_int4 else 8
        bs_bits = 4 if self.u4_scales else (8 if self.bs_u8 is not None else 16)
        total_bits = self.num_shells * (
            self.out_features * self.num_blocks * 8 * bits_per_coord
            + self.out_features * self.num_blocks * bs_bits
            + self.out_features * 16
        ) + self.in_features * 16
        if self.super_scale is not None:
            total_bits += self.num_shells * self.out_features * self.super_scale.shape[1] * 16
        if self.bias is not None:
            total_bits += self.out_features * 16
        return total_bits / float(nominal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cuda"
            and x.ndim >= 2
            and x.numel() > 0
            and self.packed_e8_points is not None
        ):
            orig_prefix = x.shape[:-1]
            x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
            bs0 = self.block_scale if self.bs_u8 is None else self.bs_u8
            ss0 = self.super_scale
            if (
                len(self.extra_packed_e8_points) == 1
                and x_2d.shape[0] == 1
                and ss0 is not None
                and getattr(self, self.extra_packed_e8_points[0]) is not None
                and getattr(self, self.extra_bs_u8[0]) is not None
                and getattr(self, self.extra_super_scale[0]) is not None
            ):
                y_2s = _try_triton_e8_packed_2shell_gemv(
                    x_2d,
                    self.packed_e8_points,
                    bs0,
                    ss0,
                    self.scale_h,
                    getattr(self, self.extra_packed_e8_points[0]),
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
            y_triton = _try_triton_e8_packed_gemv(
                x_2d,
                self.packed_e8_points,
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
                for idx in range(len(self.extra_packed_e8_points)):
                    ep = getattr(self, self.extra_packed_e8_points[idx])
                    if ep is None:
                        y_triton = None
                        break
                    ebs = getattr(self, self.extra_bs_u8[idx])
                    ess = getattr(self, self.extra_super_scale[idx])
                    y_extra = _try_triton_e8_packed_gemv(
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
                    if y_extra is None:
                        y_triton = None
                        break
                    y_triton = y_triton + y_extra
                if y_triton is not None:
                    return y_triton if x.ndim == 2 else y_triton.reshape(*orig_prefix, self.out_features)
        w = self.reconstruct_weight().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


@torch.no_grad()
def _fit_e8_shell(target_metric: torch.Tensor, in_features: int, padded_in: int, num_blocks: int,
                  lattice_gain: float, pack_int4: bool):
    m = target_metric.shape[0]
    if padded_in > in_features:
        pad = torch.zeros(m, padded_in - in_features, device=target_metric.device, dtype=torch.float32)
        w_pad = torch.cat([target_metric, pad], dim=1)
    else:
        w_pad = target_metric

    blocks = w_pad.view(m, num_blocks, 8)
    gain = min(lattice_gain, 1.45) if pack_int4 else lattice_gain
    b_scale = blocks.norm(dim=-1, keepdim=True).clamp_min(1e-6) / (2.0 * gain)
    q_blocks = nearest_e8(blocks / b_scale)
    if pack_int4:
        q_blocks = clamp_e8_int4_doubled(q_blocks)
    w_raw = (q_blocks * b_scale).reshape(m, padded_in)[:, :in_features]
    num = (target_metric * w_raw).sum(dim=1)
    den = (w_raw * w_raw).sum(dim=1).clamp_min(1e-12)
    h_opt = num / den
    return q_blocks, b_scale, h_opt, w_raw * h_opt.unsqueeze(1)


@torch.no_grad()
def quantize_linear_e8(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    lattice_gain: float = 4.0,
    num_shells: int = 1,
    pack_int4: bool = False,
) -> E8PolytopeLinear:
    """Quantize a 2D weight matrix W (out_features, in_features) onto single or multi-shell E8 lattice blocks."""
    m, n = W.shape
    layer = E8PolytopeLinear(
        in_features=n, out_features=m, bias=bias is not None, num_shells=num_shells, pack_int4=pack_int4
    ).to(W.device)
    wf = W.float()

    if hessian_diag is not None:
        sal = torch.sqrt(torch.abs(hessian_diag).clamp_min(1e-8)).to(W.device)
        sal = sal / sal.mean().clamp_min(1e-8)
    else:
        sal = torch.ones(n, device=W.device, dtype=torch.float32)

    residual_metric = wf * sal.unsqueeze(0)
    layer.scale_g.data.copy_(1.0 / sal)

    q0, bs0, h0, recon0 = _fit_e8_shell(residual_metric, n, layer.padded_in, layer.num_blocks, lattice_gain, pack_int4)
    layer.e8_points.copy_(q0)
    layer.block_scale.copy_(bs0)
    layer.scale_h.data.copy_(h0)
    residual_metric = residual_metric - recon0

    for idx, buf_name in enumerate(layer.extra_e8_points):
        qs, bss, hs, recons = _fit_e8_shell(residual_metric, n, layer.padded_in, layer.num_blocks, lattice_gain, pack_int4)
        getattr(layer, buf_name).copy_(qs)
        layer.extra_block_scale[idx].copy_(bss)
        layer.extra_scale_h[idx].data.copy_(hs)
        residual_metric = residual_metric - recons

    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.float().to(W.device))
    return layer


_INCOH_E8_LIB = None


def try_load_incoherent_e8_avx512_lib():
    """Loads prebuilt csrc/avx512/libincoherent_e8_avx512.so if present."""
    global _INCOH_E8_LIB
    if _INCOH_E8_LIB is not None:
        return _INCOH_E8_LIB
    import ctypes
    from pathlib import Path

    so_path = Path(__file__).resolve().parent.parent / "csrc" / "avx512" / "libincoherent_e8_avx512.so"
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    _INCOH_E8_LIB = lib
    return lib


class IncoherentE8Linear(nn.Module):
    """Wraps an E8PolytopeLinear quantized in orthogonal Hadamard-rotated space W * D * H."""

    def __init__(self, base_e8: E8PolytopeLinear, signs_in: torch.Tensor, block_dim: int, smooth_scales: Optional[torch.Tensor] = None):
        super().__init__()
        self.base_e8 = base_e8
        self.in_features = base_e8.in_features
        self.out_features = base_e8.out_features
        self.register_buffer("signs_in", signs_in)
        self.block_dim = int(block_dim)
        if smooth_scales is not None:
            self.register_buffer("smooth_scales", smooth_scales.float())
        else:
            self.smooth_scales = None

    def reconstruct_weight(self) -> torch.Tensor:
        w_rot = self.base_e8.reconstruct_weight()
        w = invert_incoherence_transform(w_rot, self.signs_in, block_dim=self.block_dim)
        if self.smooth_scales is not None:
            w = w / self.smooth_scales.unsqueeze(0)
        return w

    def bits_per_weight(self) -> float:
        return self.base_e8.bits_per_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cpu"
            and x.ndim == 2
            and x.shape[0] == 1
            and self.base_e8.num_shells in (1, 2)
        ):
            lib = try_load_incoherent_e8_avx512_lib()
            if lib is not None:
                import ctypes
                import numpy as np

                if not hasattr(lib, "_weft_inited"):
                    lib.incoherent_e8_gemv_f32_c.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.incoherent_e8_gemv_2shell_f32_c.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib._weft_inited = True
                out_f = self.base_e8.out_features
                in_f = self.base_e8.in_features
                x_np = np.ascontiguousarray(x.detach().numpy(), dtype=np.float32)
                signs = np.ascontiguousarray(self.signs_in.detach().numpy(), dtype=np.float32)
                pts = np.ascontiguousarray(self.base_e8.e8_points.detach().numpy(), dtype=np.float32)
                bs = np.ascontiguousarray(self.base_e8.block_scale.detach().numpy(), dtype=np.float32)
                sh = np.ascontiguousarray(self.base_e8.scale_h.detach().numpy(), dtype=np.float32)
                sg = np.ascontiguousarray(self.base_e8.scale_g.detach().numpy(), dtype=np.float32)
                b_ptr = (
                    np.ascontiguousarray(self.base_e8.bias.detach().numpy(), dtype=np.float32).ctypes.data
                    if self.base_e8.bias is not None
                    else 0
                )
                sq_ptr = (
                    np.ascontiguousarray(self.smooth_scales.detach().numpy(), dtype=np.float32).ctypes.data
                    if self.smooth_scales is not None
                    else 0
                )
                y_np = np.empty((1, out_f), dtype=np.float32)
                if self.base_e8.num_shells == 2:
                    pts1 = np.ascontiguousarray(getattr(self.base_e8, self.base_e8.extra_e8_points[0]).detach().numpy(), dtype=np.float32)
                    bs1 = np.ascontiguousarray(self.base_e8.extra_block_scale[0].detach().numpy(), dtype=np.float32)
                    sh1 = np.ascontiguousarray(self.base_e8.extra_scale_h[0].detach().numpy(), dtype=np.float32)
                    lib.incoherent_e8_gemv_2shell_f32_c(
                        x_np.ctypes.data, signs.ctypes.data, int(self.block_dim),
                        pts.ctypes.data, bs.ctypes.data, sh.ctypes.data,
                        pts1.ctypes.data, bs1.ctypes.data, sh1.ctypes.data,
                        sg.ctypes.data, b_ptr, y_np.ctypes.data, out_f, in_f, sq_ptr,
                    )
                else:
                    lib.incoherent_e8_gemv_f32_c(
                        x_np.ctypes.data, signs.ctypes.data, int(self.block_dim),
                        pts.ctypes.data, bs.ctypes.data, sh.ctypes.data, sg.ctypes.data,
                        b_ptr, y_np.ctypes.data, out_f, in_f, sq_ptr,
                    )
                return torch.from_numpy(y_np).to(dtype=x.dtype)
        x_rot = apply_incoherence_transform(
            x, self.signs_in, block_dim=self.block_dim, smooth_scales=self.smooth_scales
        )
        return self.base_e8(x_rot)


@torch.no_grad()
def quantize_linear_e8_incoherent(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    lattice_gain: float = 1.5,
    seed: int = 0,
    pack_int4: bool = False,
    num_shells: int = 1,
) -> IncoherentE8Linear:
    """Applies orthogonal Walsh-Hadamard incoherence pre-rotation on columns prior to E8 quantization."""
    _, n = W.shape
    block_dim = choose_block_dim(n, max_block=32)
    signs_in = make_rademacher_signs(n, seed=seed, device=W.device)
    w_rot = apply_incoherence_transform(W.float(), signs_in, block_dim=block_dim)
    h_rot = None
    if hessian_diag is not None:
        # In rotated coordinates the isotropic variance redistributes smoothly across blocks
        h_rot = torch.ones_like(hessian_diag) * hessian_diag.mean()
    base = quantize_linear_e8(w_rot, bias=bias, hessian_diag=h_rot, lattice_gain=lattice_gain, pack_int4=pack_int4, num_shells=num_shells)
    return IncoherentE8Linear(base, signs_in=signs_in, block_dim=block_dim).to(W.device)


@torch.no_grad()
def quantize_linear_e8_ldlq(
    W: torch.Tensor,
    X_calib: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    lattice_gain: float = 1.5,
    seed: int = 0,
    pack_int4: bool = False,
    num_shells: int = 1,
    damping: float = 1e-2,
    use_smoothquant: bool = False,
) -> IncoherentE8Linear:
    """
    LDLQ / GPTQ block-column error-feedback E8 quantization in Hadamard-rotated space:
    Propagates each 8-column block's quantization residual to remaining columns via H^{-1}.
    """
    m, n = W.shape
    w_in = W.float()
    x_in = X_calib.to(device=W.device, dtype=torch.float32).reshape(-1, n)
    sq_scales = None
    if use_smoothquant:
        from weft.calibration import compute_smoothquant_scales

        sq_scales = compute_smoothquant_scales(w_in, x_in, alpha=0.5).clamp(0.5, 2.0)
        w_in = w_in * sq_scales.unsqueeze(0)
        x_in = x_in / sq_scales.unsqueeze(0)
    block_dim = choose_block_dim(n, max_block=32)
    signs_in = make_rademacher_signs(n, seed=seed, device=W.device)
    w_rot_orig = apply_incoherence_transform(w_in, signs_in, block_dim=block_dim)
    w_rot = w_rot_orig.clone()
    x_rot = apply_incoherence_transform(x_in, signs_in, block_dim=block_dim)

    # Batched 64x64 block-diagonal Cholesky LDLQ error-feedback across all superblocks in parallel
    n_samples = max(1, x_rot.shape[0])
    super_blk = 64
    n_full = (n // super_blk) * super_blk
    if n_full > 0:
        num_sb = n_full // super_blk
        xs = x_rot[:, :n_full].reshape(n_samples, num_sb, super_blk).permute(1, 0, 2)  # (num_sb, N, 64)
        hs = torch.bmm(xs.transpose(1, 2), xs) / n_samples  # (num_sb, 64, 64)
        d_mean = hs.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        eye64 = torch.eye(super_blk, device=W.device, dtype=torch.float32).unsqueeze(0)
        hs = hs + damping * d_mean * eye64
        h_inv_s = torch.cholesky_inverse(torch.linalg.cholesky(hs))
        u_s = torch.linalg.cholesky(h_inv_s, upper=True)  # (num_sb, 64, 64)

        w_sb = w_rot[:, :n_full].reshape(m, num_sb, super_blk).permute(1, 0, 2).clone()  # (num_sb, m, 64)
        eye8 = torch.eye(8, device=W.device, dtype=torch.float32).unsqueeze(0)
        for rb0 in range(0, super_blk, 8):
            rb1 = rb0 + 8
            w_blk = w_sb[:, :, rb0:rb1]  # (num_sb, m, 8)
            b_scale = (w_blk.norm(dim=-1, keepdim=True) / (8.0 ** 0.5) / lattice_gain).clamp_min(1e-6)
            q_blk = nearest_e8((w_blk / b_scale).reshape(-1, 8)).reshape(num_sb, m, 8) * b_scale
            err = w_blk - q_blk
            w_sb[:, :, rb0:rb1] = q_blk
            if rb1 < super_blk:
                u_bb_inv = torch.linalg.solve_triangular(u_s[:, rb0:rb1, rb0:rb1], eye8, upper=True)
                gain = torch.bmm(u_bb_inv, u_s[:, rb0:rb1, rb1:])  # (num_sb, 8, 64-rb1)
                w_sb[:, :, rb1:] = w_sb[:, :, rb1:] - torch.bmm(err, gain)
        w_rot[:, :n_full] = w_sb.permute(1, 0, 2).reshape(m, n_full)

    base = quantize_linear_e8(w_rot, bias=bias, hessian_diag=None, lattice_gain=lattice_gain, pack_int4=pack_int4, num_shells=num_shells)
    return IncoherentE8Linear(base, signs_in=signs_in, block_dim=block_dim, smooth_scales=sq_scales).to(W.device)


def quantize_block_scales_u8(block_scale: torch.Tensor, group_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Compresses float16/32 (out, num_blocks, 1) block_scale to uint8 + float16 per-row/group super_scale."""
    bs = block_scale.float().squeeze(-1)  # (out, num_blocks)
    m, nb = bs.shape
    pad = (group_size - (nb % group_size)) % group_size
    if pad > 0:
        bs_p = torch.cat([bs, torch.zeros(m, pad, device=bs.device, dtype=bs.dtype)], dim=1)
    else:
        bs_p = bs
    ng = bs_p.shape[1] // group_size
    grp = bs_p.view(m, ng, group_size)
    super_s = grp.amax(dim=-1, keepdim=True).clamp_min(1e-8)
    bs_u8 = torch.clamp(torch.round((grp / super_s) * 255.0), 0.0, 255.0).to(torch.uint8).reshape(m, ng * group_size)[:, :nb]
    return bs_u8.unsqueeze(-1), super_s.squeeze(-1).to(torch.float16)


def dequantize_block_scales_u8(bs_u8: torch.Tensor, super_scale: torch.Tensor, group_size: int = 8) -> torch.Tensor:
    """Reconstructs (out, num_blocks, 1) float32 block_scale from uint8 + float16 super_scale."""
    bs = bs_u8.float().squeeze(-1)
    m, nb = bs.shape
    ng = super_scale.shape[1]
    pad = ng * group_size - nb
    if pad > 0:
        bs = torch.cat([bs, torch.zeros(m, pad, device=bs.device, dtype=bs.dtype)], dim=1)
    rec = (bs.view(m, ng, group_size) / 255.0) * super_scale.float().unsqueeze(-1)
    return rec.reshape(m, ng * group_size)[:, :nb].unsqueeze(-1)


def quantize_block_scales_u4(block_scale: torch.Tensor, group_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Compresses float16/32 (out, num_blocks, 1) block_scale to packed 4-bit nibbles + float16 super_scale."""
    bs = block_scale.float().squeeze(-1)  # (out, num_blocks)
    m, nb = bs.shape
    pad = (group_size - (nb % group_size)) % group_size
    bs_p = torch.cat([bs, torch.zeros(m, pad, device=bs.device, dtype=bs.dtype)], dim=1) if pad > 0 else bs
    ng = bs_p.shape[1] // group_size
    grp = bs_p.view(m, ng, group_size)
    super_s = grp.amax(dim=-1, keepdim=True).clamp_min(1e-8)
    q4 = torch.clamp(torch.round((grp / super_s) * 15.0), 0.0, 15.0).to(torch.uint8).reshape(m, ng * group_size)[:, :nb]
    if nb % 2 != 0:
        q4 = torch.cat([q4, torch.zeros(m, 1, device=q4.device, dtype=torch.uint8)], dim=1)
    packed = (q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)
    return packed.unsqueeze(-1), super_s.squeeze(-1).to(torch.float16)


def dequantize_block_scales_u4(
    bs_u4: torch.Tensor, super_scale: torch.Tensor, num_blocks: int, group_size: int = 8
) -> torch.Tensor:
    """Reconstructs (out, num_blocks, 1) float32 block_scale from packed 4-bit nibbles + float16 super_scale."""
    pk = bs_u4.squeeze(-1)  # (out, ceil(nb/2))
    m = pk.shape[0]
    lo = (pk & 0x0F).to(torch.float32)
    hi = ((pk >> 4) & 0x0F).to(torch.float32)
    unpacked = torch.stack([lo, hi], dim=-1).reshape(m, -1)[:, :num_blocks]
    ng = super_scale.shape[1]
    pad = ng * group_size - num_blocks
    if pad > 0:
        unpacked = torch.cat([unpacked, torch.zeros(m, pad, device=unpacked.device, dtype=torch.float32)], dim=1)
    rec = (unpacked.view(m, ng, group_size) / 15.0) * super_scale.float().unsqueeze(-1)
    return rec.reshape(m, ng * group_size)[:, :num_blocks].unsqueeze(-1)


_E8_240_CACHE: dict[str, torch.Tensor] = {}


def build_e8_240_codebook(device: Optional[torch.device] = None) -> torch.Tensor:
    """Returns (256, 8) float16 codebook: 240 minimal E8 roots (norm^2=2) + 16 zero/axis entries (1.0 BPW)."""
    key = str(device) if device is not None else "cpu"
    if key in _E8_240_CACHE:
        return _E8_240_CACHE[key]
    roots = []
    # 112 roots: (+/-1, +/-1, 0^6)
    for i in range(8):
        for j in range(i + 1, 8):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    v = [0.0] * 8
                    v[i] = s1
                    v[j] = s2
                    roots.append(v)
    # 128 roots: (+/-0.5)^8 with even number of minus signs
    for mask in range(256):
        neg = bin(mask).count("1")
        if neg % 2 == 0:
            roots.append([-0.5 if (mask >> b) & 1 else 0.5 for b in range(8)])
    assert len(roots) == 240
    # Pad to 256 with zero + 15 small axis-aligned vectors
    roots.append([0.0] * 8)
    for b in range(8):
        v = [0.0] * 8
        v[b] = 1.0
        roots.append(v)
    for b in range(7):
        v = [0.0] * 8
        v[b] = -1.0
        roots.append(v)
    cb = torch.tensor(roots, dtype=torch.float16, device=device)
    _E8_240_CACHE[key] = cb
    return cb


_E8_1BPW_LIB = None


def _try_load_e8_1bpw_avx512_lib():
    global _E8_1BPW_LIB
    if _E8_1BPW_LIB is not None:
        return _E8_1BPW_LIB
    import ctypes
    from pathlib import Path

    so_path = Path(__file__).resolve().parent.parent / "csrc" / "avx512" / "libe8_1bpw_avx512.so"
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    lib.e8_1bpw_gemv_f32_export.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    _E8_1BPW_LIB = lib
    return lib


class E8Codebook1BPWLinear(nn.Module):
    """1.0-BPW E8 codebook linear layer storing 1 uint8 root index per 8 weights + uint8 superblock scales."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, num_shells: int = 1, u4_scales: bool = False):
        super().__init__()
        if num_shells < 1:
            raise ValueError("num_shells must be >= 1")
        self.in_features = in_features
        self.out_features = out_features
        self.num_shells = num_shells
        self.u4_scales = bool(u4_scales)
        self.padded_in = ((in_features + 7) // 8) * 8
        self.num_blocks = self.padded_in // 8
        bs_cols = (self.num_blocks + 1) // 2 if self.u4_scales else self.num_blocks
        ng = (self.num_blocks + 7) // 8
        self.register_buffer("root_idx", torch.zeros(out_features, self.num_blocks, dtype=torch.uint8))
        self.register_buffer("bs_u8", torch.zeros(out_features, bs_cols, 1, dtype=torch.uint8))
        self.register_buffer("super_scale", torch.ones(out_features, ng, dtype=torch.float16))
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))

        self.extra_root_idx = []
        self.extra_bs_u8 = []
        self.extra_super_scale = []
        self.extra_scale_h = nn.ParameterList()
        for s in range(1, num_shells):
            r_name = f"extra_root_idx_{s}"
            b_name = f"extra_bs_u8_{s}"
            ss_name = f"extra_super_scale_{s}"
            self.register_buffer(r_name, torch.zeros(out_features, self.num_blocks, dtype=torch.uint8))
            self.register_buffer(b_name, torch.zeros(out_features, bs_cols, 1, dtype=torch.uint8))
            self.register_buffer(ss_name, torch.ones(out_features, ng, dtype=torch.float16))
            self.extra_root_idx.append(r_name)
            self.extra_bs_u8.append(b_name)
            self.extra_super_scale.append(ss_name)
            self.extra_scale_h.append(nn.Parameter(torch.ones(out_features, dtype=torch.float32)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def _get_shell_block_scale(self, idx: Optional[int] = None) -> torch.Tensor:
        bs_buf = self.bs_u8 if idx is None else getattr(self, self.extra_bs_u8[idx])
        ss_buf = self.super_scale if idx is None else getattr(self, self.extra_super_scale[idx])
        if self.u4_scales:
            return dequantize_block_scales_u4(bs_buf, ss_buf, self.num_blocks)
        return dequantize_block_scales_u8(bs_buf, ss_buf)

    def reconstruct_weight(self) -> torch.Tensor:
        cb = build_e8_240_codebook(device=self.root_idx.device).float()
        pts = cb[self.root_idx.long()]  # (out, num_blocks, 8)
        bs = self._get_shell_block_scale(None)
        w = (pts * bs).reshape(self.out_features, self.padded_in)[:, : self.in_features] * self.scale_h.unsqueeze(1)
        for idx in range(len(self.extra_root_idx)):
            e_pts = cb[getattr(self, self.extra_root_idx[idx]).long()]
            e_bs = self._get_shell_block_scale(idx)
            e_h = self.extra_scale_h[idx]
            w = w + (e_pts * e_bs).reshape(self.out_features, self.padded_in)[:, : self.in_features] * e_h.unsqueeze(1)
        return w * self.scale_g.unsqueeze(0)

    def bits_per_weight(self) -> float:
        nominal = max(self.in_features * self.out_features, 1)
        num_shells = 1 + len(self.extra_root_idx)
        ng = self.super_scale.shape[1]
        bs_bits = 4 if self.u4_scales else 8
        total_bits = num_shells * (
            self.out_features * self.num_blocks * 8
            + self.out_features * self.num_blocks * bs_bits
            + self.out_features * ng * 16
            + self.out_features * 16
        ) + self.in_features * 16
        if self.bias is not None:
            total_bits += self.out_features * 16
        return total_bits / float(nominal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.u4_scales
            and not torch.is_grad_enabled()
            and x.device.type == "cpu"
            and x.ndim == 2
            and x.shape[0] == 1
        ):
            lib = _try_load_e8_1bpw_avx512_lib()
            if lib is not None:
                x_np = np.ascontiguousarray(x.detach().numpy(), dtype=np.float32)
                r_np = np.ascontiguousarray(self.root_idx.detach().numpy(), dtype=np.uint8)
                bs_np = np.ascontiguousarray(self.bs_u8.detach().numpy(), dtype=np.uint8)
                ss_np = np.ascontiguousarray(self.super_scale.detach().numpy(), dtype=np.float32)
                sh_np = np.ascontiguousarray(self.scale_h.detach().numpy(), dtype=np.float32)
                sg_np = np.ascontiguousarray(self.scale_g.detach().numpy(), dtype=np.float32)
                cb_np = np.ascontiguousarray(build_e8_240_codebook().numpy(), dtype=np.float32)
                b_ptr = (
                    np.ascontiguousarray(self.bias.detach().numpy(), dtype=np.float32).ctypes.data
                    if self.bias is not None
                    else 0
                )
                y_np = np.empty((1, self.out_features), dtype=np.float32)
                lib.e8_1bpw_gemv_f32_export(
                    x_np.ctypes.data, r_np.ctypes.data, bs_np.ctypes.data,
                    ss_np.ctypes.data, sh_np.ctypes.data, sg_np.ctypes.data,
                    cb_np.ctypes.data, b_ptr, y_np.ctypes.data,
                    self.out_features, self.in_features, self.num_blocks, ss_np.shape[1],
                )
                for idx in range(len(self.extra_root_idx)):
                    er_np = np.ascontiguousarray(getattr(self, self.extra_root_idx[idx]).detach().numpy(), dtype=np.uint8)
                    ebs_np = np.ascontiguousarray(getattr(self, self.extra_bs_u8[idx]).detach().numpy(), dtype=np.uint8)
                    ess_np = np.ascontiguousarray(getattr(self, self.extra_super_scale[idx]).detach().numpy(), dtype=np.float32)
                    esh_np = np.ascontiguousarray(self.extra_scale_h[idx].detach().numpy(), dtype=np.float32)
                    y_ex = np.empty((1, self.out_features), dtype=np.float32)
                    lib.e8_1bpw_gemv_f32_export(
                        x_np.ctypes.data, er_np.ctypes.data, ebs_np.ctypes.data,
                        ess_np.ctypes.data, esh_np.ctypes.data, sg_np.ctypes.data,
                        cb_np.ctypes.data, 0, y_ex.ctypes.data,
                        self.out_features, self.in_features, self.num_blocks, ess_np.shape[1],
                    )
                    y_np += y_ex
                return torch.from_numpy(y_np).to(dtype=x.dtype)
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cuda"
            and x.ndim >= 2
            and x.numel() > 0
        ):
            orig_prefix = x.shape[:-1]
            x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
            y_triton = _try_triton_e8_1bpw_gemv(
                x_2d,
                self.root_idx,
                self.bs_u8,
                self.super_scale,
                self.scale_h,
                self.scale_g,
                self.bias,
                self.out_features,
                self.in_features,
                self.num_blocks,
                u4_scales=self.u4_scales,
            )
            if y_triton is not None:
                for idx in range(len(self.extra_root_idx)):
                    y_extra = _try_triton_e8_1bpw_gemv(
                        x_2d,
                        getattr(self, self.extra_root_idx[idx]),
                        getattr(self, self.extra_bs_u8[idx]),
                        getattr(self, self.extra_super_scale[idx]),
                        self.extra_scale_h[idx],
                        self.scale_g,
                        None,
                        self.out_features,
                        self.in_features,
                        self.num_blocks,
                        u4_scales=self.u4_scales,
                    )
                    if y_extra is None:
                        y_triton = None
                        break
                    y_triton = y_triton + y_extra
                if y_triton is not None:
                    return y_triton if x.ndim == 2 else y_triton.reshape(*orig_prefix, self.out_features)
        w = self.reconstruct_weight().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


class IncoherentE8_1BPWLinear(nn.Module):
    """1.0-BPW E8 codebook linear layer operating in Walsh-Hadamard incoherent coordinates."""

    def __init__(
        self,
        base_1bpw: E8Codebook1BPWLinear,
        signs_in: torch.Tensor,
        block_dim: int = 32,
        smooth_scales: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base_1bpw = base_1bpw
        self.block_dim = int(block_dim)
        self.in_features = base_1bpw.in_features
        self.out_features = base_1bpw.out_features
        self.register_buffer("signs_in", signs_in.to(torch.float32))
        if smooth_scales is not None:
            self.register_buffer("smooth_scales", smooth_scales.to(torch.float32))
        else:
            self.register_buffer("smooth_scales", None)

    def reconstruct_weight(self) -> torch.Tensor:
        from weft.incoherence_rotation import invert_incoherence_transform

        w_rot = self.base_1bpw.reconstruct_weight()
        w = invert_incoherence_transform(w_rot, self.signs_in, block_dim=self.block_dim)
        if self.smooth_scales is not None:
            w = w / self.smooth_scales.to(device=w.device, dtype=w.dtype).unsqueeze(0)
        return w

    def bits_per_weight(self) -> float:
        return self.base_1bpw.bits_per_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = apply_incoherence_transform(
            x, self.signs_in, block_dim=self.block_dim, smooth_scales=self.smooth_scales
        )
        return self.base_1bpw(x_rot)


@torch.no_grad()
def _fit_e8_1bpw_shell(
    target_metric: torch.Tensor,
    in_features: int,
    padded_in: int,
    num_blocks: int,
    cb: torch.Tensor,
    cb_norm: torch.Tensor,
    u4_scales: bool = False,
):
    m = target_metric.shape[0]
    if padded_in > in_features:
        w_pad = torch.cat([target_metric, torch.zeros(m, padded_in - in_features, device=target_metric.device)], dim=1)
    else:
        w_pad = target_metric
    blocks = w_pad.view(m, num_blocks, 8)
    idx = (blocks.reshape(-1, 8) @ cb_norm.t()).argmax(dim=-1).to(torch.uint8).reshape(m, num_blocks)
    pts = cb[idx.long()]
    b_scale = ((blocks * pts).sum(dim=-1, keepdim=True) / (pts * pts).sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-6)
    if u4_scales:
        bs_q, super_s = quantize_block_scales_u4(b_scale)
        b_scale_q = dequantize_block_scales_u4(bs_q, super_s, num_blocks).clamp_min(1e-6)
    else:
        bs_q, super_s = quantize_block_scales_u8(b_scale)
        b_scale_q = dequantize_block_scales_u8(bs_q, super_s).clamp_min(1e-6)
    w_raw = (pts * b_scale_q).reshape(m, padded_in)[:, :in_features]
    h_opt = (target_metric * w_raw).sum(dim=1) / (w_raw * w_raw).sum(dim=1).clamp_min(1e-12)
    return idx, bs_q, super_s, h_opt, w_raw * h_opt.unsqueeze(1)


@torch.no_grad()
def quantize_linear_e8_1bpw(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    num_shells: int = 1,
    u4_scales: bool = False,
) -> E8Codebook1BPWLinear:
    """Quantizes W to 1.0-BPW 240-root E8 codebook + uint8/uint4 superblock scales."""
    m, n = W.shape
    layer = E8Codebook1BPWLinear(
        in_features=n, out_features=m, bias=bias is not None, num_shells=num_shells, u4_scales=u4_scales
    ).to(W.device)
    wf = W.float()
    if hessian_diag is not None:
        sal = torch.sqrt(torch.abs(hessian_diag).clamp_min(1e-8)).to(W.device)
        sal = sal / sal.mean().clamp_min(1e-8)
    else:
        sal = torch.ones(n, device=W.device, dtype=torch.float32)
    w_metric = wf * sal.unsqueeze(0)
    layer.scale_g.data.copy_(1.0 / sal)
    cb = build_e8_240_codebook(device=W.device).float()
    cb_norm = cb / cb.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    idx0, bs0, ss0, h0, approx0 = _fit_e8_1bpw_shell(
        w_metric, n, layer.padded_in, layer.num_blocks, cb, cb_norm, u4_scales=u4_scales
    )
    layer.root_idx.copy_(idx0)
    layer.bs_u8.copy_(bs0)
    layer.super_scale.copy_(ss0)
    layer.scale_h.data.copy_(h0)

    residual = w_metric - approx0
    for idx in range(len(layer.extra_root_idx)):
        idxs, bss, sss, hs, approxs = _fit_e8_1bpw_shell(
            residual, n, layer.padded_in, layer.num_blocks, cb, cb_norm, u4_scales=u4_scales
        )
        getattr(layer, layer.extra_root_idx[idx]).copy_(idxs)
        getattr(layer, layer.extra_bs_u8[idx]).copy_(bss)
        getattr(layer, layer.extra_super_scale[idx]).copy_(sss)
        layer.extra_scale_h[idx].data.copy_(hs)
        residual = residual - approxs

    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.float().to(W.device))
    return layer


@torch.no_grad()
def quantize_linear_e8_1bpw_ldlq(
    W: torch.Tensor,
    X_calib: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    num_shells: int = 1,
    seed: int = 0,
    damping: float = 1e-2,
    use_smoothquant: bool = True,
    u4_scales: bool = False,
) -> IncoherentE8_1BPWLinear:
    """Incoherent Hadamard + SmoothQuant + 64x64 Cholesky LDLQ quantization onto 240-root E8 codebook."""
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
        super_blk = 64
        n_full = (n // super_blk) * super_blk
        if n_full > 0:
            cb = build_e8_240_codebook(device=W.device).float()
            cb_norm = cb / cb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            num_sb = n_full // super_blk
            xs = x_rot[:, :n_full].reshape(n_samples, num_sb, super_blk).permute(1, 0, 2)
            hs = torch.bmm(xs.transpose(1, 2), xs) / n_samples
            d_mean = hs.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
            eye64 = torch.eye(super_blk, device=W.device, dtype=torch.float32).unsqueeze(0)
            hs = hs + damping * d_mean * eye64
            h_inv_s = torch.cholesky_inverse(torch.linalg.cholesky(hs))
            u_s = torch.linalg.cholesky(h_inv_s, upper=True)
            w_sb = w_rot[:, :n_full].reshape(m, num_sb, super_blk).permute(1, 0, 2).clone()
            eye8 = torch.eye(8, device=W.device, dtype=torch.float32).unsqueeze(0)
            for rb0 in range(0, super_blk, 8):
                rb1 = rb0 + 8
                w_blk = w_sb[:, :, rb0:rb1]
                idx_b = (w_blk.reshape(-1, 8) @ cb_norm.t()).argmax(dim=-1)
                pts_b = cb[idx_b].reshape(num_sb, m, 8)
                b_sc = ((w_blk * pts_b).sum(dim=-1, keepdim=True) / (pts_b * pts_b).sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-6)
                q_blk = pts_b * b_sc
                err = w_blk - q_blk
                w_sb[:, :, rb0:rb1] = q_blk
                if rb1 < super_blk:
                    u_bb_inv = torch.linalg.solve_triangular(u_s[:, rb0:rb1, rb0:rb1], eye8, upper=True)
                    gain = torch.bmm(u_bb_inv, u_s[:, rb0:rb1, rb1:])
                    w_sb[:, :, rb1:] = w_sb[:, :, rb1:] - torch.bmm(err, gain)
            w_rot[:, :n_full] = w_sb.permute(1, 0, 2).reshape(m, n_full)

    base = quantize_linear_e8_1bpw(w_rot, bias=bias, hessian_diag=None, num_shells=num_shells, u4_scales=u4_scales)
    if num_shells > 1:
        cb = build_e8_240_codebook(device=W.device).float()
        cb_norm = cb / cb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pts0 = cb[base.root_idx.long()]
        bs0 = base._get_shell_block_scale(None)
        approx0 = (pts0 * bs0).reshape(m, base.padded_in)[:, :n] * base.scale_h.unsqueeze(1)
        residual = w_rot_orig - approx0
        for idx in range(len(base.extra_root_idx)):
            idxs, bss, sss, hs, approxs = _fit_e8_1bpw_shell(
                residual, n, base.padded_in, base.num_blocks, cb, cb_norm, u4_scales=u4_scales
            )
            getattr(base, base.extra_root_idx[idx]).copy_(idxs)
            getattr(base, base.extra_bs_u8[idx]).copy_(bss)
            getattr(base, base.extra_super_scale[idx]).copy_(sss)
            base.extra_scale_h[idx].data.copy_(hs)
            residual = residual - approxs
    return IncoherentE8_1BPWLinear(base, signs_in=signs_in, block_dim=block_dim, smooth_scales=sq_scales).to(W.device)


def _try_triton_e8_1bpw_gemv(
    x: torch.Tensor,
    root_idx: torch.Tensor,
    bs_u8: torch.Tensor,
    super_scale: torch.Tensor,
    scale_h: torch.Tensor,
    scale_g: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_features: int,
    in_features: int,
    num_blocks: int,
    u4_scales: bool = False,
) -> Optional[torch.Tensor]:
    """Fused Triton 240-root E8 codebook GEMV kernel for CUDA inference (uint8 or packed uint4 scales)."""
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_e8_1bpw_gemv, "_kernel_gemv_rowtiled"):
        @triton.jit
        def _e8_1bpw_gemv_rowtiled_kernel(
            x_ptr, r_ptr, bs_ptr, ss_ptr, sh_ptr, sg_ptr, cb_ptr, out_ptr,
            M, K_in, num_blocks, ng, bs_cols,
            BLOCK_M: tl.constexpr, BLOCK_BLK: tl.constexpr, IS_U4: tl.constexpr,
        ):
            pid = tl.program_id(0)
            m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < M
            acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            c_offs = tl.arange(0, 8)
            for blk_base in range(0, num_blocks, BLOCK_BLK):
                blk_offs = blk_base + tl.arange(0, BLOCK_BLK)
                blk_mask = blk_offs < num_blocks
                k_offs = blk_offs[:, None] * 8 + c_offs[None, :]
                k_mask = (k_offs < K_in) & blk_mask[:, None]
                xv = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                sgv = tl.load(sg_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                xs = xv * sgv  # [BLOCK_BLK, 8]

                rb_offs = m_offs[:, None] * num_blocks + blk_offs[None, :]
                rb_mask = m_mask[:, None] & blk_mask[None, :]
                r_id = tl.load(r_ptr + rb_offs, mask=rb_mask, other=0).to(tl.int32)
                if IS_U4:
                    bs_offs = m_offs[:, None] * bs_cols + (blk_offs[None, :] // 2)
                    bs_byte = tl.load(bs_ptr + bs_offs, mask=rb_mask, other=0).to(tl.int32)
                    shift = (blk_offs[None, :] & 1) * 4
                    bs_val = ((bs_byte >> shift) & 0xF).to(tl.float32) / 15.0
                else:
                    bs_val = tl.load(bs_ptr + rb_offs, mask=rb_mask, other=0).to(tl.float32) / 255.0
                ss_val = tl.load(
                    ss_ptr + m_offs * ng + (blk_base // 8),
                    mask=m_mask & ((blk_base // 8) < ng),
                    other=0.0,
                ).to(tl.float32)

                cw = tl.load(
                    cb_ptr + r_id[:, :, None] * 8 + c_offs[None, None, :],
                    mask=rb_mask[:, :, None],
                    other=0.0,
                ).to(tl.float32)
                blk_dots = tl.sum(cw * xs[None, :, :], axis=2)  # [BLOCK_M, BLOCK_BLK]
                acc += tl.sum(blk_dots * bs_val, axis=1) * ss_val

            sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + m_offs, acc * sh_val, mask=m_mask)

        _try_triton_e8_1bpw_gemv._kernel_gemv_rowtiled = _e8_1bpw_gemv_rowtiled_kernel

    if not hasattr(_try_triton_e8_1bpw_gemv, "_kernel_tiled"):
        @triton.jit
        def _e8_1bpw_gemm_tiled_kernel(
            x_ptr, r_ptr, bs_ptr, ss_ptr, sh_ptr, sg_ptr, cb_ptr, out_ptr,
            B, M, K_in, num_blocks, ng, bs_cols,
            BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr, IS_U4: tl.constexpr,
        ):
            b_blk = tl.program_id(0)
            m_blk = tl.program_id(1)
            b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
            m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            b_mask = b_offs < B
            m_mask = m_offs < M
            blk_pair = tl.arange(0, 2)
            c8 = tl.arange(0, 8)
            k16 = tl.arange(0, 16)
            acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
            for blk0 in range(0, num_blocks, 2):
                blks = blk0 + blk_pair
                blk_mask = blks < num_blocks
                r_id = tl.load(r_ptr + m_offs[:, None] * num_blocks + blks[None, :], mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.int32)
                if IS_U4:
                    bs_byte = tl.load(bs_ptr + m_offs[:, None] * bs_cols + (blks[None, :] // 2), mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.int32)
                    bs_val = ((bs_byte >> ((blks[None, :] & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                else:
                    bs_val = tl.load(bs_ptr + m_offs[:, None] * num_blocks + blks[None, :], mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.float32) / 255.0
                ss_val = tl.load(ss_ptr + m_offs[:, None] * ng + (blks[None, :] // 8), mask=m_mask[:, None] & blk_mask[None, :], other=0.0).to(tl.float32)
                scale = tl.where(blk_mask[None, :], bs_val * ss_val, 0.0)
                cw = tl.load(cb_ptr + r_id[:, :, None] * 8 + c8[None, None, :], mask=m_mask[:, None, None] & blk_mask[None, :, None], other=0.0).to(tl.float32)
                w_tile = (cw * scale[:, :, None]).reshape(BLOCK_M, 16)

                k_offs = blk0 * 8 + k16
                k_mask = k_offs < K_in
                xv = tl.load(x_ptr + b_offs[:, None] * K_in + k_offs[None, :], mask=b_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                sg = tl.load(sg_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                x_tile = xv * sg[None, :]
                acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")
            sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc * sh_val[None, :]
            out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
            tl.store(out_ptrs, acc, mask=b_mask[:, None] & m_mask[None, :])

        _try_triton_e8_1bpw_gemv._kernel_tiled = _e8_1bpw_gemm_tiled_kernel

    cb = build_e8_240_codebook(device=x.device)
    batch = int(x.shape[0])
    ng = super_scale.shape[1]
    bs_cols = (num_blocks + 1) // 2 if u4_scales else num_blocks
    xc = x if x.is_contiguous() else x.contiguous()
    rc = root_idx if root_idx.is_contiguous() else root_idx.contiguous()
    bs_c = bs_u8 if bs_u8.is_contiguous() else bs_u8.contiguous()
    bs_flat = bs_c.view(out_features, bs_cols)
    ss_c = super_scale if super_scale.is_contiguous() else super_scale.contiguous()
    sh_c = scale_h if scale_h.is_contiguous() else scale_h.contiguous()
    sg_c = scale_g if scale_g.is_contiguous() else scale_g.contiguous()
    y = torch.empty((batch, out_features), device=x.device, dtype=torch.float32)
    if batch == 1:
        BLOCK_M = 32
        BLOCK_BLK = 8
        grid = (triton.cdiv(out_features, BLOCK_M),)
        _try_triton_e8_1bpw_gemv._kernel_gemv_rowtiled[grid](
            xc,
            rc,
            bs_flat,
            ss_c,
            sh_c,
            sg_c,
            cb,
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
        _try_triton_e8_1bpw_gemv._kernel_tiled[grid](
            xc,
            rc,
            bs_flat,
            ss_c,
            sh_c,
            sg_c,
            cb,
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
    return y.to(x.dtype)


def verify_e8_coset_consistency(pts: torch.Tensor) -> bool:
    """
    Point 15: Verifies E8 lattice coset invariants (all coordinates are either all-integer
    or all-half-integer, and the coordinate sum per 8-vector is an even integer).
    """
    p = pts.float().reshape(-1, 8)
    doubled = torch.round(p * 2.0)
    if not torch.allclose(p * 2.0, doubled, atol=1e-4):
        return False
    parity = (doubled.to(torch.int64) & 1).sum(dim=-1)
    all_even_or_odd = bool(((parity == 0) | (parity == 8)).all().item())
    even_sum = bool((torch.round(p.sum(dim=-1)).to(torch.int64) % 2 == 0).all().item())
    return all_even_or_odd and even_sum


def _try_triton_e8_packed_2shell_gemv(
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
    """Fused 2-shell B==1 Triton E8 int4-nibble GEMV (loads x once, accumulates both shells in registers)."""
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_e8_packed_2shell_gemv, "_kernel"):
        @triton.jit
        def _e8_packed_u8_2shell_gemv_kernel(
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
            c8 = tl.arange(0, 8)
            nib_shifts = c8 * 4
            for blk_base in range(0, num_blocks, BLOCK_BLK):
                blk_offs = blk_base + tl.arange(0, BLOCK_BLK)
                blk_mask = blk_offs < num_blocks
                k_offs = blk_offs[:, None] * 8 + c8[None, :]
                km = (k_offs < K_in) & blk_mask[:, None]
                xs = tl.load(x_ptr + k_offs, mask=km, other=0.0).to(tl.float32) * tl.load(sg_ptr + k_offs, mask=km, other=0.0).to(tl.float32)

                rb_mask = m_mask[:, None] & blk_mask[None, :]
                pw0 = tl.load(p0_ptr + m_offs[:, None] * num_blocks + blk_offs[None, :], mask=rb_mask, other=0).to(tl.int32)
                pw1 = tl.load(p1_ptr + m_offs[:, None] * num_blocks + blk_offs[None, :], mask=rb_mask, other=0).to(tl.int32)
                n0 = (((pw0[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                n1 = (((pw1[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                d0 = tl.sum(n0.to(tl.float32) * xs[None, :, :] * 0.5, axis=2)
                d1 = tl.sum(n1.to(tl.float32) * xs[None, :, :] * 0.5, axis=2)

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
                sm = m_mask & ((blk_base // 8) < ng)
                sv0 = tl.load(ss0_ptr + m_offs * ng + (blk_base // 8), mask=sm, other=0.0).to(tl.float32)
                sv1 = tl.load(ss1_ptr + m_offs * ng + (blk_base // 8), mask=sm, other=0.0).to(tl.float32)
                acc0 += tl.sum(d0 * bv0, axis=1) * sv0
                acc1 += tl.sum(d1 * bv1, axis=1) * sv1

            val = acc0 * tl.load(sh0_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32) + \
                  acc1 * tl.load(sh1_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + m_offs, val, mask=m_mask)
        _try_triton_e8_packed_2shell_gemv._kernel = _e8_packed_u8_2shell_gemv_kernel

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
    BLOCK_M = 32
    BLOCK_BLK = 8
    _try_triton_e8_packed_2shell_gemv._kernel[(triton.cdiv(out_features, BLOCK_M),)](
        xc, sgc,
        p0_u32, b0_f, s0_c, h0_c,
        p1_u32, b1_f, s1_c, h1_c,
        y, out_features, in_features, num_blocks, ng, bs_cols,
        BLOCK_M=BLOCK_M, BLOCK_BLK=BLOCK_BLK, IS_U4=u4_scales,
    )
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    return y if x.dtype == torch.float32 else y.to(x.dtype)


def _try_triton_e8_packed_gemv(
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
    """Fused Triton int4-nibble E8 tiled GEMM kernel (supports fp32 block_scale, uint8 bs_u8, or uint4 bs_u4 + fp16 super_scale)."""
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if super_scale is not None:
        if not hasattr(_try_triton_e8_packed_gemv, "_kernel_u8_rowtiled"):
            @triton.jit
            def _e8_packed_u8_gemv_rowtiled_kernel(
                x_ptr, p_u32_ptr, bs_ptr, ss_ptr, sh_ptr, sg_ptr, out_ptr,
                M, K_in, num_blocks, ng, bs_cols,
                BLOCK_M: tl.constexpr, BLOCK_BLK: tl.constexpr, IS_U4: tl.constexpr,
            ):
                pid = tl.program_id(0)
                m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m_offs < M
                acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
                c8 = tl.arange(0, 8)
                nib_shifts = c8 * 4
                for blk_base in range(0, num_blocks, BLOCK_BLK):
                    blk_offs = blk_base + tl.arange(0, BLOCK_BLK)
                    blk_mask = blk_offs < num_blocks
                    k_offs = blk_offs[:, None] * 8 + c8[None, :]
                    km = (k_offs < K_in) & blk_mask[:, None]
                    xs = tl.load(x_ptr + k_offs, mask=km, other=0.0).to(tl.float32) * tl.load(sg_ptr + k_offs, mask=km, other=0.0).to(tl.float32)

                    rb_mask = m_mask[:, None] & blk_mask[None, :]
                    p_words = tl.load(p_u32_ptr + m_offs[:, None] * num_blocks + blk_offs[None, :], mask=rb_mask, other=0).to(tl.int32)
                    nibs = (((p_words[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                    blk_dots = tl.sum(nibs.to(tl.float32) * xs[None, :, :] * 0.5, axis=2)
                    if IS_U4:
                        bs_offs = m_offs[:, None] * bs_cols + (blk_offs[None, :] // 2)
                        bs_byte = tl.load(bs_ptr + bs_offs, mask=rb_mask, other=0).to(tl.int32)
                        bs_val = ((bs_byte >> ((blk_offs[None, :] & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                    else:
                        bs_offs = m_offs[:, None] * num_blocks + blk_offs[None, :]
                        bs_val = tl.load(bs_ptr + bs_offs, mask=rb_mask, other=0).to(tl.float32) / 255.0
                    ss_val = tl.load(
                        ss_ptr + m_offs * ng + (blk_base // 8),
                        mask=m_mask & ((blk_base // 8) < ng),
                        other=0.0,
                    ).to(tl.float32)
                    acc += tl.sum(blk_dots * bs_val, axis=1) * ss_val

                sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + m_offs, acc * sh_val, mask=m_mask)

            _try_triton_e8_packed_gemv._kernel_u8_rowtiled = _e8_packed_u8_gemv_rowtiled_kernel

        if not hasattr(_try_triton_e8_packed_gemv, "_kernel_u8_tiled"):
            @triton.jit
            def _e8_packed_u8_gemm_tiled_kernel(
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
                blk_pair = tl.arange(0, 2)
                k16 = tl.arange(0, 16)
                acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
                for blk0 in range(0, num_blocks, 2):
                    blks = blk0 + blk_pair
                    blk_mask = blks < num_blocks
                    if IS_U4:
                        bs_byte = tl.load(bs_ptr + m_offs[:, None] * bs_cols + (blks[None, :] // 2), mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.int32)
                        bs_val = ((bs_byte >> ((blks[None, :] & 1) * 4)) & 0xF).to(tl.float32) / 15.0
                    else:
                        bs_val = tl.load(bs_ptr + m_offs[:, None] * num_blocks + blks[None, :], mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.float32) / 255.0
                    ss_val = tl.load(ss_ptr + m_offs[:, None] * ng + (blks[None, :] // 8), mask=m_mask[:, None] & blk_mask[None, :], other=0.0).to(tl.float32)
                    bs = tl.where(blk_mask[None, :], bs_val * ss_val, 0.0)

                    p_words = tl.load(p_u32_ptr + m_offs[:, None] * num_blocks + blks[None, :], mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.int32)
                    nibs = (((p_words[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                    w_tile = (nibs.to(tl.float32) * (0.5 * bs)[:, :, None]).reshape(BLOCK_M, 16)

                    k_offs = blk0 * 8 + k16
                    k_mask = k_offs < K_in
                    xv = tl.load(x_ptr + b_offs[:, None] * K_in + k_offs[None, :], mask=b_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                    sg = tl.load(sg_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                    x_tile = xv * sg[None, :]
                    acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")
                sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                acc = acc * sh_val[None, :]
                out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
                tl.store(out_ptrs, acc, mask=b_mask[:, None] & m_mask[None, :])

            _try_triton_e8_packed_gemv._kernel_u8_tiled = _e8_packed_u8_gemm_tiled_kernel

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
            BLOCK_M = 32
            BLOCK_BLK = 8
            grid = (triton.cdiv(out_features, BLOCK_M),)
            _try_triton_e8_packed_gemv._kernel_u8_rowtiled[grid](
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
            _try_triton_e8_packed_gemv._kernel_u8_tiled[grid](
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
    if not hasattr(_try_triton_e8_packed_gemv, "_kernel_tiled"):
        @triton.jit
        def _e8_packed_gemm_tiled_kernel(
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
            blk_pair = tl.arange(0, 2)
            k16 = tl.arange(0, 16)
            acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
            for blk0 in range(0, num_blocks, 2):
                blks = blk0 + blk_pair
                blk_mask = blks < num_blocks
                bs = tl.load(bs_ptr + m_offs[:, None] * num_blocks + blks[None, :], mask=m_mask[:, None] & blk_mask[None, :], other=0.0).to(tl.float32)
                bs = tl.where(blk_mask[None, :], bs, 0.0)
                p_words = tl.load(p_u32_ptr + m_offs[:, None] * num_blocks + blks[None, :], mask=m_mask[:, None] & blk_mask[None, :], other=0).to(tl.int32)
                nibs = (((p_words[:, :, None] >> nib_shifts[None, None, :]) & 0x0F) << 28) >> 28
                w_tile = (nibs.to(tl.float32) * (0.5 * bs)[:, :, None]).reshape(BLOCK_M, 16)

                k_offs = blk0 * 8 + k16
                k_mask = k_offs < K_in
                xv = tl.load(x_ptr + b_offs[:, None] * K_in + k_offs[None, :], mask=b_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                sg = tl.load(sg_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                x_tile = xv * sg[None, :]
                acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")
            sh_val = tl.load(sh_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc * sh_val[None, :]
            out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
            tl.store(out_ptrs, acc, mask=b_mask[:, None] & m_mask[None, :])

        _try_triton_e8_packed_gemv._kernel_tiled = _e8_packed_gemm_tiled_kernel

    batch = int(x.shape[0])
    BLOCK_B = 16
    BLOCK_M = 16
    y = torch.empty((batch, out_features), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(batch, BLOCK_B), triton.cdiv(out_features, BLOCK_M))
    pc_u32 = packed_u8.contiguous().view(torch.int32)
    _try_triton_e8_packed_gemv._kernel_tiled[grid](
        x.contiguous(),
        pc_u32,
        block_scale.reshape(out_features, num_blocks).contiguous(),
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


def verify_e8_coset_consistency(pts: torch.Tensor) -> bool:
    """
    Point 15: Verifies E8 lattice coset invariants (all coordinates are either all-integer
    or all-half-integer, and the coordinate sum per 8-vector is an even integer).
    """
    p = pts.float().reshape(-1, 8)
    doubled = torch.round(p * 2.0)
    if not torch.allclose(p * 2.0, doubled, atol=1e-4):
        return False
    parity = (doubled.to(torch.int64) & 1).sum(dim=-1)
    all_even_or_odd = bool(((parity == 0) | (parity == 8)).all().item())
    even_sum = bool((torch.round(p.sum(dim=-1)).to(torch.int64) % 2 == 0).all().item())
    return all_even_or_odd and even_sum
