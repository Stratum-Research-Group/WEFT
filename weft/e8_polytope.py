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

        # Primary shell buffers (kept directly named e8_points / block_scale / scale_h for C++/container compat)
        self.register_buffer(
            "e8_points",
            torch.zeros(out_features, self.num_blocks, 8, dtype=torch.float16),
        )
        self.register_buffer("packed_e8_points", None)
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))
        self.block_scale = nn.Parameter(torch.ones(out_features, self.num_blocks, 1, dtype=torch.float32))

        # Optional additional residual shells (shell >= 1)
        self.extra_e8_points = []
        self.extra_packed_e8_points = []
        self.extra_block_scale = nn.ParameterList()
        self.extra_scale_h = nn.ParameterList()
        for s in range(1, num_shells):
            buf_name = f"extra_e8_points_{s}"
            pbuf_name = f"extra_packed_e8_points_{s}"
            self.register_buffer(buf_name, torch.zeros(out_features, self.num_blocks, 8, dtype=torch.float16))
            self.register_buffer(pbuf_name, None)
            self.extra_e8_points.append(buf_name)
            self.extra_packed_e8_points.append(pbuf_name)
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

    def reconstruct_weight(self) -> torch.Tensor:
        pts0 = self._get_shell_points(None)
        q_scaled = (pts0 * self.block_scale).reshape(self.out_features, self.padded_in)
        w = q_scaled[:, : self.in_features] * self.scale_h.unsqueeze(1)
        for idx in range(len(self.extra_e8_points)):
            eq = self._get_shell_points(idx)
            eb = self.extra_block_scale[idx]
            eh = self.extra_scale_h[idx]
            w = w + (eq * eb).reshape(self.out_features, self.padded_in)[:, : self.in_features] * eh.unsqueeze(1)
        return w * self.scale_g.unsqueeze(0)

    def bits_per_weight(self) -> float:
        nominal = max(self.in_features * self.out_features, 1)
        bits_per_coord = 4 if self.pack_int4 else 8
        total_bits = self.num_shells * (
            self.out_features * self.num_blocks * 8 * bits_per_coord
            + (self.out_features * self.num_blocks + self.out_features) * 16
        ) + self.in_features * 16
        if self.bias is not None:
            total_bits += self.out_features * 16
        return total_bits / float(nominal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cuda"
            and x.ndim == 2
            and x.shape[0] == 1
            and self.num_shells == 1
            and self.packed_e8_points is not None
        ):
            y_triton = _try_triton_e8_packed_gemv(
                x,
                self.packed_e8_points,
                self.block_scale,
                self.scale_h,
                self.scale_g,
                self.bias,
                self.out_features,
                self.in_features,
                self.num_blocks,
            )
            if y_triton is not None:
                return y_triton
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
        if self.smooth_scales is not None:
            x = x / self.smooth_scales.to(dtype=x.dtype)
        x_rot = apply_incoherence_transform(x, self.signs_in, block_dim=self.block_dim)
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
    w_rot = apply_incoherence_transform(w_in, signs_in, block_dim=block_dim).clone()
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


class E8Codebook1BPWLinear(nn.Module):
    """1.0-BPW E8 codebook linear layer storing 1 uint8 root index per 8 weights + uint8 superblock scales."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.padded_in = ((in_features + 7) // 8) * 8
        self.num_blocks = self.padded_in // 8
        ng = (self.num_blocks + 7) // 8
        self.register_buffer("root_idx", torch.zeros(out_features, self.num_blocks, dtype=torch.uint8))
        self.register_buffer("bs_u8", torch.zeros(out_features, self.num_blocks, 1, dtype=torch.uint8))
        self.register_buffer("super_scale", torch.ones(out_features, ng, dtype=torch.float16))
        self.scale_h = nn.Parameter(torch.ones(out_features, dtype=torch.float32))
        self.scale_g = nn.Parameter(torch.ones(in_features, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def reconstruct_weight(self) -> torch.Tensor:
        cb = build_e8_240_codebook(device=self.root_idx.device).float()
        pts = cb[self.root_idx.long()]  # (out, num_blocks, 8)
        bs = dequantize_block_scales_u8(self.bs_u8, self.super_scale)
        w = (pts * bs).reshape(self.out_features, self.padded_in)[:, : self.in_features]
        return w * self.scale_h.unsqueeze(1) * self.scale_g.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cuda"
            and x.ndim == 2
            and x.shape[0] == 1
            and self.num_shells == 1
            and self.packed_e8_points is not None
        ):
            y_triton = _try_triton_e8_packed_gemv(
                x,
                self.packed_e8_points,
                self.block_scale,
                self.scale_h,
                self.scale_g,
                self.bias,
                self.out_features,
                self.in_features,
                self.num_blocks,
            )
            if y_triton is not None:
                return y_triton
        w = self.reconstruct_weight().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


@torch.no_grad()
def quantize_linear_e8_1bpw(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
) -> E8Codebook1BPWLinear:
    """Quantizes W to 1.0-BPW 240-root E8 codebook + uint8 superblock scales (~2.0 BPW total)."""
    m, n = W.shape
    layer = E8Codebook1BPWLinear(in_features=n, out_features=m, bias=bias is not None).to(W.device)
    wf = W.float()
    if hessian_diag is not None:
        sal = torch.sqrt(torch.abs(hessian_diag).clamp_min(1e-8)).to(W.device)
        sal = sal / sal.mean().clamp_min(1e-8)
    else:
        sal = torch.ones(n, device=W.device, dtype=torch.float32)
    w_metric = wf * sal.unsqueeze(0)
    layer.scale_g.data.copy_(1.0 / sal)
    if layer.padded_in > n:
        w_pad = torch.cat([w_metric, torch.zeros(m, layer.padded_in - n, device=W.device)], dim=1)
    else:
        w_pad = w_metric
    blocks = w_pad.view(m, layer.num_blocks, 8)
    cb = build_e8_240_codebook(device=W.device).float()  # (256, 8)
    cb_norm = cb / cb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    # Match each 8D block to the closest E8 root direction (cosine similarity)
    normed = blocks.reshape(-1, 8)
    idx = (normed @ cb_norm.t()).argmax(dim=-1).to(torch.uint8).reshape(m, layer.num_blocks)
    pts = cb[idx.long()]
    # Optimal least-squares block scale before uint8 superblock quantization
    b_scale = ((blocks * pts).sum(dim=-1, keepdim=True) / (pts * pts).sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-6)
    bs_u8, super_s = quantize_block_scales_u8(b_scale)
    b_scale_q = dequantize_block_scales_u8(bs_u8, super_s).clamp_min(1e-6)
    layer.root_idx.copy_(idx)
    layer.bs_u8.copy_(bs_u8)
    layer.super_scale.copy_(super_s)
    w_raw = (pts * b_scale_q).reshape(m, layer.padded_in)[:, :n] * layer.scale_g.data.unsqueeze(0)
    h_opt = (wf * w_raw).sum(dim=1) / (w_raw * w_raw).sum(dim=1).clamp_min(1e-12)
    layer.scale_h.data.copy_(h_opt)
    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.float().to(W.device))
    return layer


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
) -> Optional[torch.Tensor]:
    """Fused Triton int4-nibble E8 GEMV kernel for CUDA batch=1 inference (no temporary W tensor)."""
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None
    if not hasattr(_try_triton_e8_packed_gemv, "_kernel"):
        @triton.jit
        def _e8_packed_gemv_kernel(
            x_ptr, p_ptr, bs_ptr, sh_ptr, sg_ptr, out_ptr,
            M, K_in, num_blocks,
            BLOCK_K: tl.constexpr,
        ):
            row = tl.program_id(0)
            if row >= M:
                return
            acc = 0.0
            for blk in range(0, num_blocks):
                bs = tl.load(bs_ptr + row * num_blocks + blk).to(tl.float32)
                p_base = row * (num_blocks * 4) + blk * 4
                k_base = blk * 8
                for b_idx in range(4):
                    byte_val = tl.load(p_ptr + p_base + b_idx).to(tl.int32)
                    lo = ((byte_val & 0x0F) << 28) >> 28
                    hi = (((byte_val >> 4) & 0x0F) << 28) >> 28
                    k0 = k_base + 2 * b_idx
                    k1 = k0 + 1
                    if k0 < K_in:
                        xv0 = tl.load(x_ptr + k0).to(tl.float32) * tl.load(sg_ptr + k0).to(tl.float32)
                        acc += xv0 * (lo.to(tl.float32) * 0.5 * bs)
                    if k1 < K_in:
                        xv1 = tl.load(x_ptr + k1).to(tl.float32) * tl.load(sg_ptr + k1).to(tl.float32)
                        acc += xv1 * (hi.to(tl.float32) * 0.5 * bs)
            acc = acc * tl.load(sh_ptr + row).to(tl.float32)
            tl.store(out_ptr + row, acc)

        _try_triton_e8_packed_gemv._kernel = _e8_packed_gemv_kernel

    y = torch.empty((1, out_features), device=x.device, dtype=torch.float32)
    grid = (out_features,)
    _try_triton_e8_packed_gemv._kernel[grid](
        x.reshape(-1).contiguous(),
        packed_u8.contiguous(),
        block_scale.reshape(out_features, num_blocks).contiguous(),
        scale_h.contiguous(),
        scale_g.contiguous(),
        y.reshape(-1),
        out_features,
        in_features,
        num_blocks,
        BLOCK_K=8,
    )
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    return y.to(x.dtype)
