"""
WEFT Binary Model Container Format (.weft)
===========================================
Native sub-bit / binary parameter storage specification for extreme parameter-scale
foundation models (0.1 to 1.0 BPW). Implements LittleBit-2 low-rank binary factorizations
with Dual-SVID, channel-wise and rank-1 scale vectors, and zero-copy mmap deserialization.

File Header Specification (64 bytes):
    - Magic Bytes (8 bytes): b"WEFTMOD\x01"
    - Version (uint16): Major, Minor
    - Flags (uint16): Compression / Bitfield flags
    - Header Size (uint32): Byte offset to layer table
    - Metadata JSON Size (uint32): Length of architecture config block
    - Num Layers (uint32): Number of quantized transformer blocks
    - Hidden Size (uint32): Model embedding dimension (d_model)
    - Vocab Size (uint32): Vocabulary size
    - Total Parameters (uint64): Total nominal uncompressed parameters
    - Checksum (uint64): CRC64 / xxHash of binary payload
    - Reserved (16 bytes): Future extensions (sparsity masks, dynamic routing)

Layer Table & Factor Chunk Layout:
    For each linear operator (Q, K, V, O, Gate, Up, Down), per path (primary + residual):
        - Tensor ID / Name (e.g., "layers.0.mlp.down_proj.path0")
        - d_in, d_out, rank r (uint32 each)
        - Scales:
            * h: (d_out,) float16
            * l: (r,) float16
            * g: (d_in,) float16
        - Packed Binary Bitboards:
            * U_b: (d_out, ceil(r / 32)) uint32 (column-packed signed bits: +1 -> 1, -1 -> 0)
            * V_b: (d_in, ceil(r / 32)) uint32
"""

import os
import io
import json
import struct
import zlib
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union, Any

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _try_triton_subbit_forward(
    x_2d: torch.Tensor,
    u_packed: nn.ParameterList,
    v_packed: nn.ParameterList,
    scale_h: nn.ParameterList,
    scale_l: nn.ParameterList,
    scale_g: nn.ParameterList,
    bias: Optional[torch.Tensor],
    out_features: int,
    in_features: int,
    rank: int,
    num_paths: int,
) -> Optional[torch.Tensor]:
    if not (_HAS_TRITON and x_2d.is_cuda):
        return None
    if not hasattr(_try_triton_subbit_forward, "_v_gemv"):
        @triton.jit
        def _subbit_v_gemv_kernel(
            x_ptr, g_ptr, v_ptr, l_ptr, z_ptr,
            K_in, R, W, SPLIT_K: tl.constexpr, BLOCK_K: tl.constexpr,
        ):
            w_idx = tl.program_id(0)
            sk = tl.program_id(1)
            bits = tl.arange(0, 32)
            r_offs = w_idx * 32 + bits
            r_mask = r_offs < R
            l_val = tl.load(l_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            chunk = tl.cdiv(K_in, SPLIT_K)
            k_start = sk * chunk
            k_end = tl.minimum(k_start + chunk, K_in)
            acc = tl.zeros((32,), dtype=tl.float32)
            for k_base in range(k_start, k_end, BLOCK_K):
                k_offs = k_base + tl.arange(0, BLOCK_K)
                k_mask = k_offs < k_end
                xv = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                gv = tl.load(g_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                xg = xv * gv
                vw = tl.load(v_ptr + k_offs * W + w_idx, mask=k_mask, other=0).to(tl.int32)
                ubits = ((vw[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0
                acc += tl.sum(xg[:, None] * ubits, axis=0)
            tl.atomic_add(z_ptr + r_offs, acc * l_val, mask=r_mask)

        @triton.jit
        def _subbit_u_gemv_kernel(
            z_ptr, u_ptr, h_ptr, out_ptr,
            M, R, W, ACCUMULATE: tl.constexpr, BLOCK_M: tl.constexpr,
        ):
            m_blk = tl.program_id(0)
            m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < M
            bits = tl.arange(0, 32)
            acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for w_idx in range(0, W):
                r_offs = w_idx * 32 + bits
                r_mask = r_offs < R
                zv = tl.load(z_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                uw = tl.load(u_ptr + m_offs * W + w_idx, mask=m_mask, other=0).to(tl.int32)
                ubits = ((uw[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0
                ubits = tl.where(r_mask[None, :], ubits, 0.0)
                acc += tl.sum(ubits * zv[None, :], axis=1)
            hv = tl.load(h_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            val = acc * hv
            if ACCUMULATE:
                prev = tl.load(out_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                val = prev + val
            tl.store(out_ptr + m_offs, val, mask=m_mask)

        @triton.jit
        def _subbit_v_gemv_2path_kernel(
            x_ptr, g0_ptr, v0_ptr, l0_ptr, g1_ptr, v1_ptr, l1_ptr, z_ptr,
            K_in, R, W, SPLIT_K: tl.constexpr, BLOCK_K: tl.constexpr,
        ):
            p_idx = tl.program_id(0)
            w_idx = tl.program_id(1)
            sk = tl.program_id(2)
            bits = tl.arange(0, 32)
            r_offs = w_idx * 32 + bits
            r_mask = r_offs < R
            g_ptr = g0_ptr if p_idx == 0 else g1_ptr
            v_ptr = v0_ptr if p_idx == 0 else v1_ptr
            l_ptr = l0_ptr if p_idx == 0 else l1_ptr
            l_val = tl.load(l_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            chunk = tl.cdiv(K_in, SPLIT_K)
            k_start = sk * chunk
            k_end = tl.minimum(k_start + chunk, K_in)
            acc = tl.zeros((32,), dtype=tl.float32)
            for k_base in range(k_start, k_end, BLOCK_K):
                k_offs = k_base + tl.arange(0, BLOCK_K)
                k_mask = k_offs < k_end
                xv = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                gv = tl.load(g_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                xg = xv * gv
                vw = tl.load(v_ptr + k_offs * W + w_idx, mask=k_mask, other=0).to(tl.int32)
                ubits = ((vw[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0
                acc += tl.sum(xg[:, None] * ubits, axis=0)
            tl.atomic_add(z_ptr + p_idx * R + r_offs, acc * l_val, mask=r_mask)

        @triton.jit
        def _subbit_u_gemv_2path_kernel(
            z_ptr, u0_ptr, h0_ptr, u1_ptr, h1_ptr, out_ptr,
            M, R, W, BLOCK_M: tl.constexpr,
        ):
            m_blk = tl.program_id(0)
            m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < M
            bits = tl.arange(0, 32)
            acc0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for w_idx in range(0, W):
                r_offs = w_idx * 32 + bits
                r_mask = r_offs < R
                zv0 = tl.load(z_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                zv1 = tl.load(z_ptr + R + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                uw0 = tl.load(u0_ptr + m_offs * W + w_idx, mask=m_mask, other=0).to(tl.int32)
                uw1 = tl.load(u1_ptr + m_offs * W + w_idx, mask=m_mask, other=0).to(tl.int32)
                ub0 = tl.where(r_mask[None, :], ((uw0[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0, 0.0)
                ub1 = tl.where(r_mask[None, :], ((uw1[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0, 0.0)
                acc0 += tl.sum(ub0 * zv0[None, :], axis=1)
                acc1 += tl.sum(ub1 * zv1[None, :], axis=1)
            hv0 = tl.load(h0_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            hv1 = tl.load(h1_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + m_offs, acc0 * hv0 + acc1 * hv1, mask=m_mask)

        @triton.jit
        def _subbit_v_gemm_kernel(
            x_ptr, g_ptr, v_ptr, l_ptr, z_ptr,
            B, K_in, R, W, BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr,
        ):
            b_blk = tl.program_id(0)
            w_idx = tl.program_id(1)
            b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
            b_mask = b_offs < B
            bits = tl.arange(0, 32)
            r_offs = w_idx * 32 + bits
            r_mask = r_offs < R
            l_val = tl.load(l_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            acc = tl.zeros((BLOCK_B, 32), dtype=tl.float32)
            for k_base in range(0, K_in, BLOCK_K):
                k_offs = k_base + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K_in
                xv = tl.load(x_ptr + b_offs[:, None] * K_in + k_offs[None, :], mask=b_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                gv = tl.load(g_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                xg = xv * gv[None, :]
                vw = tl.load(v_ptr + k_offs * W + w_idx, mask=k_mask, other=0).to(tl.int32)
                ubits = ((vw[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0
                acc += tl.dot(xg, ubits, input_precision="ieee")
            acc = acc * l_val[None, :]
            tl.store(z_ptr + b_offs[:, None] * R + r_offs[None, :], acc, mask=b_mask[:, None] & r_mask[None, :])

        @triton.jit
        def _subbit_u_gemm_kernel(
            z_ptr, u_ptr, h_ptr, out_ptr,
            B, M, R, W, ACCUMULATE: tl.constexpr, BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr,
        ):
            b_blk = tl.program_id(0)
            m_blk = tl.program_id(1)
            b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
            m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            b_mask = b_offs < B
            m_mask = m_offs < M
            bits = tl.arange(0, 32)
            acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
            for w_idx in range(0, W):
                r_offs = w_idx * 32 + bits
                r_mask = r_offs < R
                zv = tl.load(z_ptr + b_offs[:, None] * R + r_offs[None, :], mask=b_mask[:, None] & r_mask[None, :], other=0.0).to(tl.float32)
                uw = tl.load(u_ptr + m_offs * W + w_idx, mask=m_mask, other=0).to(tl.int32)
                ubits = ((uw[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0
                ubits = tl.where(r_mask[None, :], ubits, 0.0)
                acc += tl.dot(zv, tl.trans(ubits), input_precision="ieee")
            hv = tl.load(h_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            val = acc * hv[None, :]
            out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
            out_mask = b_mask[:, None] & m_mask[None, :]
            if ACCUMULATE:
                prev = tl.load(out_ptrs, mask=out_mask, other=0.0).to(tl.float32)
                val = prev + val
            tl.store(out_ptrs, val, mask=out_mask)

        @triton.jit
        def _subbit_u_gemm_2path_kernel(
            z0_ptr, u0_ptr, h0_ptr, z1_ptr, u1_ptr, h1_ptr, out_ptr,
            B, M, R, W, BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr,
        ):
            b_blk = tl.program_id(0)
            m_blk = tl.program_id(1)
            b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
            m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            b_mask = b_offs < B
            m_mask = m_offs < M
            bits = tl.arange(0, 32)
            acc0 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
            for w_idx in range(0, W):
                r_offs = w_idx * 32 + bits
                r_mask = r_offs < R
                z_mask = b_mask[:, None] & r_mask[None, :]
                zv0 = tl.load(z0_ptr + b_offs[:, None] * R + r_offs[None, :], mask=z_mask, other=0.0).to(tl.float32)
                zv1 = tl.load(z1_ptr + b_offs[:, None] * R + r_offs[None, :], mask=z_mask, other=0.0).to(tl.float32)
                uw0 = tl.load(u0_ptr + m_offs * W + w_idx, mask=m_mask, other=0).to(tl.int32)
                uw1 = tl.load(u1_ptr + m_offs * W + w_idx, mask=m_mask, other=0).to(tl.int32)
                ub0 = tl.where(r_mask[None, :], ((uw0[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0, 0.0)
                ub1 = tl.where(r_mask[None, :], ((uw1[:, None] >> bits[None, :]) & 1).to(tl.float32) * 2.0 - 1.0, 0.0)
                acc0 += tl.dot(zv0, tl.trans(ub0), input_precision="ieee")
                acc1 += tl.dot(zv1, tl.trans(ub1), input_precision="ieee")
            hv0 = tl.load(h0_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            hv1 = tl.load(h1_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            val = acc0 * hv0[None, :] + acc1 * hv1[None, :]
            out_ptrs = out_ptr + b_offs[:, None] * M + m_offs[None, :]
            tl.store(out_ptrs, val, mask=b_mask[:, None] & m_mask[None, :])

        _try_triton_subbit_forward._v_gemv = _subbit_v_gemv_kernel
        _try_triton_subbit_forward._u_gemv = _subbit_u_gemv_kernel
        _try_triton_subbit_forward._v_gemv_2p = _subbit_v_gemv_2path_kernel
        _try_triton_subbit_forward._u_gemv_2p = _subbit_u_gemv_2path_kernel
        _try_triton_subbit_forward._v_gemm = _subbit_v_gemm_kernel
        _try_triton_subbit_forward._u_gemm = _subbit_u_gemm_kernel
        _try_triton_subbit_forward._u_gemm_2p = _subbit_u_gemm_2path_kernel

    B = int(x_2d.shape[0])
    W = (rank + 31) // 32
    xc = x_2d.contiguous()
    out = torch.empty((B, out_features), device=x_2d.device, dtype=torch.float32)
    if B == 1 and num_paths == 2:
        z_cache = getattr(_try_triton_subbit_forward, "_z_cache", None)
        if z_cache is None:
            z_cache = {}
            _try_triton_subbit_forward._z_cache = z_cache
        z_key = (str(x_2d.device), rank, 2)
        z2 = z_cache.get(z_key)
        if z2 is None:
            z2 = torch.empty((2, rank), device=x_2d.device, dtype=torch.float32)
            z_cache[z_key] = z2
        z2.zero_()
        up0 = u_packed[0] if u_packed[0].is_contiguous() else u_packed[0].contiguous()
        vp0 = v_packed[0] if v_packed[0].is_contiguous() else v_packed[0].contiguous()
        gp0 = scale_g[0] if scale_g[0].is_contiguous() else scale_g[0].contiguous()
        lp0 = scale_l[0] if scale_l[0].is_contiguous() else scale_l[0].contiguous()
        hp0 = scale_h[0] if scale_h[0].is_contiguous() else scale_h[0].contiguous()
        up1 = u_packed[1] if u_packed[1].is_contiguous() else u_packed[1].contiguous()
        vp1 = v_packed[1] if v_packed[1].is_contiguous() else v_packed[1].contiguous()
        gp1 = scale_g[1] if scale_g[1].is_contiguous() else scale_g[1].contiguous()
        lp1 = scale_l[1] if scale_l[1].is_contiguous() else scale_l[1].contiguous()
        hp1 = scale_h[1] if scale_h[1].is_contiguous() else scale_h[1].contiguous()
        SPLIT_K = 16
        _try_triton_subbit_forward._v_gemv_2p[(2, W, SPLIT_K)](
            xc, gp0, vp0, lp0, gp1, vp1, lp1, z2,
            in_features, rank, W, SPLIT_K=SPLIT_K, BLOCK_K=64,
        )
        _try_triton_subbit_forward._u_gemv_2p[(triton.cdiv(out_features, 64),)](
            z2, up0, hp0, up1, hp1, out,
            out_features, rank, W, BLOCK_M=64,
        )
        if bias is not None:
            out = out + bias.float().unsqueeze(0)
        return out
    if num_paths == 2:
        BLOCK_B = 16
        up0 = u_packed[0] if u_packed[0].is_contiguous() else u_packed[0].contiguous()
        vp0 = v_packed[0] if v_packed[0].is_contiguous() else v_packed[0].contiguous()
        gp0 = scale_g[0] if scale_g[0].is_contiguous() else scale_g[0].contiguous()
        lp0 = scale_l[0] if scale_l[0].is_contiguous() else scale_l[0].contiguous()
        hp0 = scale_h[0] if scale_h[0].is_contiguous() else scale_h[0].contiguous()
        up1 = u_packed[1] if u_packed[1].is_contiguous() else u_packed[1].contiguous()
        vp1 = v_packed[1] if v_packed[1].is_contiguous() else v_packed[1].contiguous()
        gp1 = scale_g[1] if scale_g[1].is_contiguous() else scale_g[1].contiguous()
        lp1 = scale_l[1] if scale_l[1].is_contiguous() else scale_l[1].contiguous()
        hp1 = scale_h[1] if scale_h[1].is_contiguous() else scale_h[1].contiguous()
        z0 = torch.empty((B, rank), device=x_2d.device, dtype=torch.float32)
        z1 = torch.empty((B, rank), device=x_2d.device, dtype=torch.float32)
        _try_triton_subbit_forward._v_gemm[(triton.cdiv(B, BLOCK_B), W)](
            xc, gp0, vp0, lp0, z0,
            B, in_features, rank, W, BLOCK_B=BLOCK_B, BLOCK_K=32,
        )
        _try_triton_subbit_forward._v_gemm[(triton.cdiv(B, BLOCK_B), W)](
            xc, gp1, vp1, lp1, z1,
            B, in_features, rank, W, BLOCK_B=BLOCK_B, BLOCK_K=32,
        )
        _try_triton_subbit_forward._u_gemm_2p[(triton.cdiv(B, BLOCK_B), triton.cdiv(out_features, 32))](
            z0, up0, hp0, z1, up1, hp1, out,
            B, out_features, rank, W, BLOCK_B=BLOCK_B, BLOCK_M=32,
        )
        if bias is not None:
            out = out + bias.float().unsqueeze(0)
        return out
    if B == 1:
        z_cache = getattr(_try_triton_subbit_forward, "_z_cache", None)
        if z_cache is None:
            z_cache = {}
            _try_triton_subbit_forward._z_cache = z_cache
        z_key = (str(x_2d.device), rank)
        z = z_cache.get(z_key)
        if z is None:
            z = torch.empty((1, rank), device=x_2d.device, dtype=torch.float32)
            z_cache[z_key] = z
    else:
        z = torch.empty((B, rank), device=x_2d.device, dtype=torch.float32)

    for p in range(num_paths):
        up = u_packed[p] if u_packed[p].is_contiguous() else u_packed[p].contiguous()
        vp = v_packed[p] if v_packed[p].is_contiguous() else v_packed[p].contiguous()
        gp = scale_g[p] if scale_g[p].is_contiguous() else scale_g[p].contiguous()
        lp = scale_l[p] if scale_l[p].is_contiguous() else scale_l[p].contiguous()
        hp = scale_h[p] if scale_h[p].is_contiguous() else scale_h[p].contiguous()
        if B == 1:
            z.zero_()
            SPLIT_K = 16
            _try_triton_subbit_forward._v_gemv[(W, SPLIT_K)](
                xc, gp, vp, lp, z,
                in_features, rank, W, SPLIT_K=SPLIT_K, BLOCK_K=64,
            )
            _try_triton_subbit_forward._u_gemv[(triton.cdiv(out_features, 64),)](
                z, up, hp, out,
                out_features, rank, W, ACCUMULATE=(p > 0), BLOCK_M=64,
            )
        else:
            BLOCK_B = 16
            _try_triton_subbit_forward._v_gemm[(triton.cdiv(B, BLOCK_B), W)](
                xc, gp, vp, lp, z,
                B, in_features, rank, W, BLOCK_B=BLOCK_B, BLOCK_K=32,
            )
            _try_triton_subbit_forward._u_gemm[(triton.cdiv(B, BLOCK_B), triton.cdiv(out_features, 32))](
                z, up, hp, out,
                B, out_features, rank, W, ACCUMULATE=(p > 0), BLOCK_B=BLOCK_B, BLOCK_M=32,
            )
    if bias is not None:
        out = out + bias.float().unsqueeze(0)
    return out


class BlockDiagonalSubBitLinear(nn.Module):
    """
    Point 16: Partitions (out_features, in_features) into `num_groups` independent
    `WeftSubBitLinear` blocks to avoid the global rank-64 bottleneck.
    """

    def __init__(self, in_features: int, out_features: int, num_groups: int = 4, rank_per_group: int = 32, bias: bool = False):
        super().__init__()
        if in_features % num_groups != 0 or out_features % num_groups != 0:
            raise ValueError("in_features and out_features must be divisible by num_groups")
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.in_g = in_features // num_groups
        self.out_g = out_features // num_groups
        self.blocks = nn.ModuleList([
            WeftSubBitLinear(self.in_g, self.out_g, rank=rank_per_group, num_paths=2, bias=False)
            for _ in range(num_groups)
        ])
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = x.split(self.in_g, dim=-1)
        outs = [blk(c) for blk, c in zip(self.blocks, chunks)]
        y = torch.cat(outs, dim=-1)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y


WEFT_MAGIC = b"WEFTMOD\x01"
WEFT_VERSION_MAJOR = 1
WEFT_VERSION_MINOR = 1  # 1: real payload checksum + optional dense (fp16) entries; minor 0 files still load
HEADER_STRUCT = struct.Struct("<8sHHIIIIIIQQ16s")
# Fields: magic(8s), major(H), minor(H), header_len(I), meta_len(I), num_layers(I), hidden_size(I), vocab_size(I), reserved_u32(I), total_params(Q), checksum(Q), reserved(16s)


class WeftSubBitLinear(nn.Module):
    """
    Sub-bit Linear operator executing the dual-path LittleBit-2 forward pass:
    y = x @ W_hat^T
    where W_hat = W_path0 + W_path1
    W_path = diag(h) @ (U_b @ diag(l) @ V_b^T) @ diag(g)
    with U_b in {-1, +1}^(d_out x r) and V_b in {-1, +1}^(d_in x r) stored as packed uint32 bitboards.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        num_paths: int = 2,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.num_paths = num_paths
        self.words_per_rank = (rank + 31) // 32

        # Parameters per path
        self.u_packed = nn.ParameterList()
        self.v_packed = nn.ParameterList()
        self.scale_h = nn.ParameterList()
        self.scale_l = nn.ParameterList()
        self.scale_g = nn.ParameterList()

        for _ in range(num_paths):
            # U_b: (out_features, words_per_rank) as int32 with full 32-bit random sign bit distribution
            u = torch.randint(-0x80000000, 0x7FFFFFFF, (out_features, self.words_per_rank), dtype=torch.int32)
            v = torch.randint(-0x80000000, 0x7FFFFFFF, (in_features, self.words_per_rank), dtype=torch.int32)
            self.u_packed.append(nn.Parameter(u, requires_grad=False))
            self.v_packed.append(nn.Parameter(v, requires_grad=False))

            # Scales in FP16 / BF16
            self.scale_h.append(nn.Parameter(torch.ones(out_features, dtype=torch.float16)))
            self.scale_l.append(nn.Parameter(torch.ones(rank, dtype=torch.float16)))
            self.scale_g.append(nn.Parameter(torch.ones(in_features, dtype=torch.float16)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16))
        else:
            self.register_parameter("bias", None)

    @staticmethod
    def unpack_bitboard(packed: torch.Tensor, rank: int) -> torch.Tensor:
        """
        Unpacks (N, words_per_rank) uint32 bitboards into (N, rank) bipolar float values {-1.0, +1.0}.
        Bit 1 -> +1.0, Bit 0 -> -1.0.
        """
        device = packed.device
        N, num_words = packed.shape
        shifts = torch.arange(32, device=device, dtype=torch.int32)
        
        # (N, num_words, 32)
        expanded = (packed.unsqueeze(-1) >> shifts) & 1
        bipolar = (expanded.float() * 2.0 - 1.0).view(N, num_words * 32)
        return bipolar[:, :rank]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Vectorized forward pass computing dual-path low-rank binary reconstruction:
        y = sum_p [ ( ( (x * g_p) @ V_b,p ) * l_p ) @ U_b,p^T ] * h_p
        """
        orig_dtype = x.dtype
        if not torch.is_grad_enabled() and x.is_cuda and _HAS_TRITON:
            x_2d = x.reshape(-1, self.in_features)
            y_triton = _try_triton_subbit_forward(
                x_2d,
                self.u_packed,
                self.v_packed,
                self.scale_h,
                self.scale_l,
                self.scale_g,
                self.bias,
                self.out_features,
                self.in_features,
                self.rank,
                self.num_paths,
            )
            if y_triton is not None:
                return y_triton.reshape(*x.shape[:-1], self.out_features).to(orig_dtype)

        x_float = x.to(torch.float32)
        out = torch.zeros(*x.shape[:-1], self.out_features, device=x.device, dtype=torch.float32)

        for p in range(self.num_paths):
            U_b = self.unpack_bitboard(self.u_packed[p], self.rank)  # (d_out, r)
            V_b = self.unpack_bitboard(self.v_packed[p], self.rank)  # (d_in, r)

            g = self.scale_g[p].to(torch.float32)  # (d_in,)
            l = self.scale_l[p].to(torch.float32)  # (r,)
            h = self.scale_h[p].to(torch.float32)  # (d_out,)

            # Path forward:
            x_g = x_float * g
            z = torch.matmul(x_g, V_b)
            z_l = z * l
            y_raw = torch.matmul(z_l, U_b.t())
            y_p = y_raw * h

            out += y_p

        if self.bias is not None:
            out += self.bias.to(torch.float32)

        return out.to(orig_dtype)

    def reconstruct_weight(self) -> torch.Tensor:
        """
        Reconstructs the full uncompressed weight tensor:
        W_hat = sum_p [ diag(h_p) @ (U_b,p @ diag(l_p) @ V_b,p^T) @ diag(g_p) ]
        Shape: (out_features, in_features)
        """
        W = torch.zeros(self.out_features, self.in_features, device=self.u_packed[0].device, dtype=torch.float32)
        for p in range(self.num_paths):
            U_b = self.unpack_bitboard(self.u_packed[p], self.rank).to(torch.float32)  # (d_out, r)
            V_b = self.unpack_bitboard(self.v_packed[p], self.rank).to(torch.float32)  # (d_in, r)
            g = self.scale_g[p].to(torch.float32).unsqueeze(0)  # (1, d_in)
            l = self.scale_l[p].to(torch.float32).unsqueeze(0)  # (1, r)
            h = self.scale_h[p].to(torch.float32).unsqueeze(1)  # (d_out, 1)

            # (U_b * h) @ (V_b * l)^T * g
            V_scaled = (V_b * l).t() * g  # (r, d_in)
            U_scaled = U_b * h            # (d_out, r)
            W += torch.matmul(U_scaled, V_scaled)

        return W

    def bits_per_weight(self) -> float:
        """
        Calculates exact bits per uncompressed weight including all learnable scale parameters.
        """
        nominal_weights = self.in_features * self.out_features
        bits_per_path = (self.out_features * self.rank) + (self.in_features * self.rank) + \
                        (self.out_features + self.rank + self.in_features) * 16
        total_bits = self.num_paths * bits_per_path
        if self.bias is not None:
            total_bits += self.out_features * 16
        return total_bits / nominal_weights


def _load_extra_shell_scales(target_mod: Any, idx: int, sh: dict, num_blocks: int, is_u4: bool, packed_runtime: bool) -> None:
    if "super_scale" in sh:
        bs_t = torch.from_numpy(np.ascontiguousarray(sh["block_scale"]))
        ss_t = torch.from_numpy(np.ascontiguousarray(sh["super_scale"]))
        if packed_runtime:
            target_mod.register_buffer(target_mod.extra_bs_u8[idx], bs_t)
            target_mod.register_buffer(target_mod.extra_super_scale[idx], ss_t)
        else:
            from weft.e8_polytope import dequantize_block_scales_u4, dequantize_block_scales_u8

            ebs = dequantize_block_scales_u4(bs_t, ss_t, num_blocks) if is_u4 else dequantize_block_scales_u8(bs_t, ss_t)
            target_mod.extra_block_scale[idx].data.copy_(ebs)
    else:
        target_mod.extra_block_scale[idx].data.copy_(torch.from_numpy(sh["block_scale"].astype(np.float32)))


def quantize_embedding_pq(arr: np.ndarray, subdim: int = 64, num_centroids: int = 256, iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Product Quantization for large 2D embedding tables (V, D) -> (codes[V, M] uint8, centroids[M, K, subdim] float16).
    Uses batched PyTorch k-means on CUDA when available.
    """
    v_rows, d_cols = arr.shape
    m_sub = d_cols // subdim
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_cpu = torch.from_numpy(np.ascontiguousarray(arr)).view(v_rows, m_sub, subdim)

    sample_n = min(v_rows, 8192)
    gen = torch.Generator(device="cpu").manual_seed(0)
    perm = torch.randperm(v_rows, generator=gen)[:sample_n]
    xs = x_cpu[perm].to(device=dev, dtype=torch.float32).permute(1, 0, 2).contiguous()  # (M, sample_n, subdim)
    centroids = xs[:, :num_centroids, :].clone()  # (M, K, subdim)

    for _ in range(iters):
        dists = torch.cdist(xs, centroids)
        assign = dists.argmin(dim=-1)
        new_c = torch.zeros_like(centroids)
        counts = torch.zeros((m_sub, num_centroids, 1), device=dev, dtype=torch.float32)
        new_c.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, subdim), xs)
        counts.scatter_add_(1, assign.unsqueeze(-1), torch.ones((m_sub, sample_n, 1), device=dev, dtype=torch.float32))
        empty = counts.squeeze(-1) == 0
        centroids = torch.where(empty.unsqueeze(-1), centroids, new_c / counts.clamp_min(1.0))

    del xs
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    codes = torch.empty((v_rows, m_sub), device="cpu", dtype=torch.uint8)
    chunk = 8192
    for r0 in range(0, v_rows, chunk):
        r1 = min(v_rows, r0 + chunk)
        xc = x_cpu[r0:r1].to(device=dev, dtype=torch.float32).permute(1, 0, 2)  # (M, chunk, subdim)
        idx = torch.cdist(xc, centroids).argmin(dim=-1).t()  # (chunk, M)
        codes[r0:r1] = idx.to(torch.uint8).cpu()

    return codes.numpy(), centroids.cpu().to(torch.float16).numpy()


def dequantize_embedding_pq(codes: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Reconstructs (V, D) float16 embedding table from PQ codes[V, M] and centroids[M, K, subdim]."""
    v_rows, m_sub = codes.shape
    subdim = centroids.shape[2]
    out = np.empty((v_rows, m_sub * subdim), dtype=np.float16)
    for m in range(m_sub):
        out[:, m * subdim: (m + 1) * subdim] = centroids[m][codes[:, m]]
    return out


def quantize_embedding_rvq(arr: np.ndarray, subdim: int = 32, num_centroids: int = 256, iters: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2-stage Residual Vector Quantization (RVQ) for large 2D embedding tables."""
    codes0, cent0 = quantize_embedding_pq(arr, subdim=subdim, num_centroids=num_centroids, iters=iters)
    recon0 = dequantize_embedding_pq(codes0, cent0).astype(np.float32)
    residual = arr.astype(np.float32) - recon0
    codes1, cent1 = quantize_embedding_pq(residual, subdim=subdim, num_centroids=num_centroids, iters=iters)
    return codes0, cent0, codes1, cent1


def dequantize_embedding_rvq(codes0: np.ndarray, cent0: np.ndarray, codes1: np.ndarray, cent1: np.ndarray) -> np.ndarray:
    """Reconstructs (V, D) float16 embedding table from 2-stage RVQ codes and centroids."""
    r0 = dequantize_embedding_pq(codes0, cent0).astype(np.float32)
    r1 = dequantize_embedding_pq(codes1, cent1).astype(np.float32)
    return (r0 + r1).astype(np.float16)


def quantize_embedding_zipf_rvq(
    arr: np.ndarray,
    head_rows: int = 4096,
    subdim: int = 32,
    num_centroids: int = 256,
    iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Point 3 (ZipfTheorems.lean): Keeps the top `head_rows` most frequent token rows in `float16`
    and compresses the long tail `[head_rows:]` with 2-stage RVQ.
    """
    head_fp16 = arr[:head_rows].astype(np.float16)
    c0, cent0, c1, cent1 = quantize_embedding_rvq(arr[head_rows:], subdim=subdim, num_centroids=num_centroids, iters=iters)
    return head_fp16, c0, cent0, c1, cent1


def dequantize_embedding_zipf_rvq(
    head_fp16: np.ndarray,
    codes0: np.ndarray,
    cent0: np.ndarray,
    codes1: np.ndarray,
    cent1: np.ndarray,
) -> np.ndarray:
    """Reconstructs (V, D) float16 embedding table from Zipf head + 2-stage RVQ tail."""
    tail_fp16 = dequantize_embedding_rvq(codes0, cent0, codes1, cent1)
    return np.concatenate([head_fp16, tail_fp16], axis=0)


def pack_subbyte_indices(indices: np.ndarray, bits: int = 6) -> tuple[np.ndarray, int]:
    """Point 6: Packs integer indices (< 2^bits) into a compact uint32 bitstream."""
    if bits not in (4, 6):
        raise ValueError(f"bits must be 4 or 6, got {bits}")
    flat = np.asarray(indices, dtype=np.uint32).ravel()
    total = int(flat.size)
    if bits == 4:
        if total % 2 != 0:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.uint32)])
        packed = (flat[0::2] & 0xF) | ((flat[1::2] & 0xF) << 4)
        return packed.astype(np.uint8), total
    # 6-bit packing: 4 indices (24 bits) per 3 bytes
    pad = (-total) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint32)])
    g = flat.reshape(-1, 4)
    w = (g[:, 0] & 0x3F) | ((g[:, 1] & 0x3F) << 6) | ((g[:, 2] & 0x3F) << 12) | ((g[:, 3] & 0x3F) << 18)
    b0 = (w & 0xFF).astype(np.uint8)
    b1 = ((w >> 8) & 0xFF).astype(np.uint8)
    b2 = ((w >> 16) & 0xFF).astype(np.uint8)
    return np.stack([b0, b1, b2], axis=1).ravel(), total


def unpack_subbyte_indices(packed: np.ndarray, total: int, bits: int = 6) -> np.ndarray:
    """Unpacks 4-bit or 6-bit packed indices back to uint8."""
    if bits == 4:
        p = np.asarray(packed, dtype=np.uint8).ravel()
        out = np.empty(p.size * 2, dtype=np.uint8)
        out[0::2] = p & 0xF
        out[1::2] = (p >> 4) & 0xF
        return out[:total]
    if bits == 6:
        b = np.asarray(packed, dtype=np.uint32).reshape(-1, 3)
        w = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        out = np.stack([w & 0x3F, (w >> 6) & 0x3F, (w >> 12) & 0x3F, (w >> 18) & 0x3F], axis=1).ravel()
        return out[:total].astype(np.uint8)
    raise ValueError(f"bits must be 4 or 6, got {bits}")


def joint_compress_per_layer_basis(
    embed_per_layer: torch.Tensor,
    model_proj: torch.Tensor,
    rank: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Point 7: Jointly compresses `embed_tokens_per_layer` (V, D_pl) and `per_layer_model_projection` (D_pl, d_model)
    using a single shared orthonormal basis Q (D_pl, rank) -> (embed_coords[V, rank], Q[D_pl, rank], proj_coords[rank, d_model]).
    """
    u, _, _ = torch.linalg.svd(model_proj.float(), full_matrices=False)
    q_basis = u[:, :rank].contiguous()  # (D_pl, rank)
    embed_coords = (embed_per_layer.float() @ q_basis).to(torch.float16)
    proj_coords = (q_basis.t() @ model_proj.float()).to(torch.float16)
    return embed_coords, q_basis.to(torch.float16), proj_coords


def factorize_lm_head_lowrank_sparse(
    lm_head_w: torch.Tensor,
    rank: int = 256,
    outlier_frac: float = 0.01,
) -> dict[str, torch.Tensor]:
    """
    Point 4: Factors `lm_head` (V, d) into an int8-quantized low-rank core (U_i8, U_scale, V_fp16)
    plus exact float16 sparse outlier rows for the highest-norm/error vocabulary entries.
    """
    wf = lm_head_w.float()
    v_rows, d_cols = wf.shape
    r = min(rank, min(v_rows, d_cols))
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    u_r = u[:, :r] * s[:r].unsqueeze(0)
    v_r = vh[:r, :]  # (r, d)
    recon = u_r @ v_r
    row_err = (wf - recon).norm(dim=-1)
    k_out = max(1, int(v_rows * outlier_frac))
    out_idx = torch.topk(row_err, k=k_out).indices
    out_rows = wf[out_idx].to(torch.float16)

    u_max = u_r.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    u_scale = (u_max / 127.0).to(torch.float16)
    u_i8 = torch.clamp(torch.round(u_r / u_scale.float()), -127, 127).to(torch.int8)
    return {
        "u_i8": u_i8,
        "u_scale": u_scale,
        "v_fp16": v_r.to(torch.float16),
        "outlier_idx": out_idx.to(torch.int32),
        "outlier_rows": out_rows,
    }


def compute_container_asymptotic_bpw(container: "WeftModelContainer") -> Dict[str, float]:
    """
    Point 32 (AsymptoticBPW.lean): Exact bits-per-weight accounting across all
    quantized linear layers (including scales, signs, and codebook headers) and dense tensors.
    """
    quant_bits = 0
    quant_params = 0
    for edata in container.e8_layers.values():
        quant_params += int(edata["in_features"]) * int(edata["out_features"])
        for k in ("q_int8", "block_scale", "scale_h", "scale_g", "signs_in", "smooth_scales", "super_scale"):
            if k in edata and edata[k] is not None:
                quant_bits += int(np.asarray(edata[k]).nbytes) * 8
        for sh in edata.get("extra_shells", []):
            for arr in sh.values():
                quant_bits += int(np.asarray(arr).nbytes) * 8
    for tdata in container.tensors.values():
        quant_params += int(tdata["in_features"]) * int(tdata["out_features"])
        for p in tdata.get("paths", []):
            for arr in p.values():
                quant_bits += int(np.asarray(arr).nbytes) * 8
    dense_bits = sum(int(np.asarray(v).nbytes) * 8 for v in container.dense.values())
    dense_params = sum(int(np.asarray(v).size) for k, v in container.dense.items() if ".__" not in k)
    tot_params = max(1, quant_params + dense_params)
    return {
        "quant_bpw": round(quant_bits / max(1, quant_params), 4),
        "total_bpw": round((quant_bits + dense_bits) / tot_params, 4),
        "quant_mb": round(quant_bits / 8 / (1024 * 1024), 2),
        "dense_mb": round(dense_bits / 8 / (1024 * 1024), 2),
    }


def fit_carvq_corrective_adaptor(
    w_orig: torch.Tensor,
    w_quant: torch.Tensor,
    rank: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Stage 1 (CARVQ, EMNLP Findings 2026): Fits a lightweight low-rank corrective adaptor
    (A[V, r], B[r, d]) to the embedding quantization residual `W_orig - W_quant`.
    """
    res = w_orig.float() - w_quant.float()
    r = min(rank, min(res.shape))
    if min(res.shape) > 1024 and r < min(res.shape) // 4:
        u, s, v = torch.svd_lowrank(res, q=r, niter=2)
        vh = v.t()
    else:
        u, s, vh = torch.linalg.svd(res, full_matrices=False)
    a = (u[:, :r] * s[:r].unsqueeze(0)).to(torch.float16)
    b = vh[:r, :].to(torch.float16)
    return a, b


def apply_carvq_corrective_adaptor(w_quant: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Applies the CARVQ corrective adaptor: `W_quant + A @ B`."""
    return (w_quant.float() + a.float() @ b.float()).to(w_quant.dtype)


def compress_payload_block(raw_bytes: bytes) -> tuple[bytes, str]:
    """Point 37: Compresses payload bytes with zstd when available, falling back to zlib."""
    try:
        import zstandard as zstd  # type: ignore

        return zstd.ZstdCompressor(level=3).compress(raw_bytes), "zstd"
    except Exception:
        return zlib.compress(raw_bytes, level=6), "zlib"


def decompress_payload_block(comp_bytes: bytes, codec: str = "zlib") -> bytes:
    """Decompresses a payload block encoded with `zstd` or `zlib`."""
    if codec == "zstd":
        import zstandard as zstd  # type: ignore

        return zstd.ZstdDecompressor().decompress(comp_bytes)
    return zlib.decompress(comp_bytes)


class WeftModelContainer:
    """
    Reader and Writer for the .weft binary model format.
    Supports memory-mapping (mmap), header serialization, and streaming parameter extraction.
    """
    def __init__(self, metadata: Optional[Dict[str, Any]] = None):
        self.metadata = metadata or {}
        self.tensors: Dict[str, Dict[str, Any]] = {}
        # Dense fp16 tensors (embeddings, lm_head, norms, other 1D weights), stored raw.
        self.dense: Dict[str, np.ndarray] = {}
        # E8 lattice polytope linear layers
        self.e8_layers: Dict[str, Dict[str, Any]] = {}

    def add_e8_linear(self, name: str, layer: Any, pack_int4: bool = False, u8_scales: bool = False, u4_scales: bool = False) -> None:
        """Stores an E8PolytopeLinear module losslessly (q_int8 or 4-bit nibbles) + fp16, uint8, or uint4 superblock scales."""
        from weft.e8_polytope import (
            clamp_e8_int4_doubled,
            pack_int4_nibbles,
            quantize_block_scales_u4,
            quantize_block_scales_u8,
        )

        use_pack = bool(pack_int4 or getattr(layer, "pack_int4", False))
        q0 = layer.e8_points.detach().cpu()
        if use_pack:
            q0 = clamp_e8_int4_doubled(q0)
        q0_i8 = np.rint(q0.numpy() * 2.0).astype(np.int8)
        q0_buf = pack_int4_nibbles(q0_i8) if use_pack else q0_i8

        extra_shells = []
        for idx, buf_name in enumerate(getattr(layer, "extra_e8_points", [])):
            qs = getattr(layer, buf_name).detach().cpu()
            if use_pack:
                qs = clamp_e8_int4_doubled(qs)
            qs_i8 = np.rint(qs.numpy() * 2.0).astype(np.int8)
            sh_dict = {
                "q_data": pack_int4_nibbles(qs_i8) if use_pack else qs_i8,
                "scale_h": layer.extra_scale_h[idx].detach().cpu().numpy().astype(np.float16),
            }
            if u4_scales:
                bs_q, ss = quantize_block_scales_u4(layer.extra_block_scale[idx].detach().cpu())
                sh_dict["block_scale"] = bs_q.numpy().astype(np.uint8)
                sh_dict["super_scale"] = ss.numpy().astype(np.float16)
            elif u8_scales:
                bs_u8, ss = quantize_block_scales_u8(layer.extra_block_scale[idx].detach().cpu())
                sh_dict["block_scale"] = bs_u8.numpy().astype(np.uint8)
                sh_dict["super_scale"] = ss.numpy().astype(np.float16)
            else:
                sh_dict["block_scale"] = layer.extra_block_scale[idx].detach().cpu().numpy().astype(np.float16)
            extra_shells.append(sh_dict)

        entry = {
            "in_features": int(layer.in_features),
            "out_features": int(layer.out_features),
            "num_blocks": int(layer.num_blocks),
            "num_shells": int(getattr(layer, "num_shells", 1)),
            "packed_int4": use_pack,
            "u4_scales": bool(u4_scales),
            "q_int8": q0_buf,
            "q_shape": [int(layer.out_features), int(layer.num_blocks), 8],
            "scale_h": layer.scale_h.detach().cpu().numpy().astype(np.float16),
            "scale_g": layer.scale_g.detach().cpu().numpy().astype(np.float16),
            "extra_shells": extra_shells,
            "bias": layer.bias.detach().cpu().numpy().astype(np.float16) if layer.bias is not None else None,
        }
        if u4_scales:
            bs_q, ss = quantize_block_scales_u4(layer.block_scale.detach().cpu())
            entry["block_scale"] = bs_q.numpy().astype(np.uint8)
            entry["super_scale"] = ss.numpy().astype(np.float16)
        elif u8_scales:
            bs_u8, ss = quantize_block_scales_u8(layer.block_scale.detach().cpu())
            entry["block_scale"] = bs_u8.numpy().astype(np.uint8)
            entry["super_scale"] = ss.numpy().astype(np.float16)
        else:
            entry["block_scale"] = layer.block_scale.detach().cpu().numpy().astype(np.float16)
        self.e8_layers[name] = entry

    def get_e8_linear(self, name: str, packed_runtime: bool = False):
        """Instantiates and populates an E8PolytopeLinear (or IncoherentE8Linear) module from container storage."""
        from weft.e8_polytope import E8PolytopeLinear, unpack_int4_nibbles

        d = self.e8_layers[name]
        if d.get("kind") == "e8_incoherent":
            return self.get_incoherent_e8_linear(name, packed_runtime=packed_runtime)
        if d.get("kind") == "leech24_polytope":
            return self.get_leech24_linear(name, packed_runtime=packed_runtime)
        if d.get("kind") == "leech24_incoherent":
            return self.get_incoherent_leech24_linear(name, packed_runtime=packed_runtime)
        if d.get("kind") == "e8_1bpw":
            return self.get_e8_1bpw_linear(name)
        if d.get("kind") == "e8_1bpw_incoherent":
            return self.get_incoherent_e8_1bpw_linear(name)
        packed = bool(d.get("packed_int4", False))
        num_shells = int(d.get("num_shells", 1))
        q_shape = tuple(d.get("q_shape", (d["out_features"], d["num_blocks"], 8)))
        layer = E8PolytopeLinear(
            in_features=d["in_features"],
            out_features=d["out_features"],
            bias=d["bias"] is not None,
            num_shells=num_shells,
            pack_int4=packed,
        )
        is_u4 = bool(d.get("u4_scales", False))
        if is_u4 and packed_runtime:
            layer.u4_scales = True
        if "super_scale" in d:
            if packed_runtime:
                layer.register_buffer("bs_u8", torch.from_numpy(np.ascontiguousarray(d["block_scale"])))
                layer.register_buffer("super_scale", torch.from_numpy(np.ascontiguousarray(d["super_scale"])))
                layer.register_parameter("block_scale", None)
            else:
                from weft.e8_polytope import dequantize_block_scales_u4, dequantize_block_scales_u8

                bs_t = torch.from_numpy(np.ascontiguousarray(d["block_scale"]))
                ss_t = torch.from_numpy(np.ascontiguousarray(d["super_scale"]))
                bs0 = dequantize_block_scales_u4(bs_t, ss_t, d["num_blocks"]) if is_u4 else dequantize_block_scales_u8(bs_t, ss_t)
                layer.block_scale.data.copy_(bs0)
        else:
            layer.block_scale.data.copy_(torch.from_numpy(d["block_scale"].astype(np.float32)))
        layer.scale_h.data.copy_(torch.from_numpy(d["scale_h"].astype(np.float32)))
        layer.scale_g.data.copy_(torch.from_numpy(d["scale_g"].astype(np.float32)))

        if packed and packed_runtime:
            layer.register_buffer("packed_e8_points", torch.from_numpy(np.ascontiguousarray(d["q_int8"])))
            layer.register_buffer("e8_points", None)
            for idx, sh in enumerate(d.get("extra_shells", [])):
                layer.register_buffer(layer.extra_packed_e8_points[idx], torch.from_numpy(np.ascontiguousarray(sh["q_data"])))
                layer.register_buffer(layer.extra_e8_points[idx], None)
                _load_extra_shell_scales(layer, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                layer.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        else:
            q0 = unpack_int4_nibbles(d["q_int8"], q_shape) if packed else d["q_int8"]
            layer.e8_points.copy_(torch.from_numpy((q0.astype(np.float32) * 0.5).astype(np.float16)))
            for idx, sh in enumerate(d.get("extra_shells", [])):
                qs = unpack_int4_nibbles(sh["q_data"], q_shape) if packed else sh["q_data"]
                getattr(layer, layer.extra_e8_points[idx]).copy_(torch.from_numpy((qs.astype(np.float32) * 0.5).astype(np.float16)))
                _load_extra_shell_scales(layer, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                layer.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))

        if d["bias"] is not None and layer.bias is not None:
            layer.bias.data.copy_(torch.from_numpy(d["bias"].astype(np.float32)))
        return layer

    def add_incoherent_e8_linear(self, name: str, layer: Any, pack_int4: bool = False, u8_scales: bool = False, u4_scales: bool = False) -> None:
        """Stores an IncoherentE8Linear module (base_e8 + Rademacher signs + block_dim)."""
        self.add_e8_linear(name, layer.base_e8, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
        self.e8_layers[name]["kind"] = "e8_incoherent"
        self.e8_layers[name]["signs_in"] = layer.signs_in.detach().cpu().numpy().astype(np.int8)
        self.e8_layers[name]["block_dim"] = int(layer.block_dim)
        if getattr(layer, "smooth_scales", None) is not None:
            self.e8_layers[name]["smooth_scales"] = layer.smooth_scales.detach().cpu().numpy().astype(np.float16)

    def get_incoherent_e8_linear(self, name: str, packed_runtime: bool = False):
        """Instantiates and populates an IncoherentE8Linear module from container storage."""
        from weft.e8_polytope import E8PolytopeLinear, IncoherentE8Linear, unpack_int4_nibbles

        d = self.e8_layers[name]
        packed = bool(d.get("packed_int4", False))
        num_shells = int(d.get("num_shells", 1))
        q_shape = tuple(d.get("q_shape", (d["out_features"], d["num_blocks"], 8)))
        base = E8PolytopeLinear(
            in_features=d["in_features"],
            out_features=d["out_features"],
            bias=d["bias"] is not None,
            num_shells=num_shells,
            pack_int4=packed,
        )
        is_u4 = bool(d.get("u4_scales", False))
        if is_u4 and packed_runtime:
            base.u4_scales = True
        if "super_scale" in d:
            if packed_runtime:
                base.register_buffer("bs_u8", torch.from_numpy(np.ascontiguousarray(d["block_scale"])))
                base.register_buffer("super_scale", torch.from_numpy(np.ascontiguousarray(d["super_scale"])))
                base.register_parameter("block_scale", None)
            else:
                from weft.e8_polytope import dequantize_block_scales_u4, dequantize_block_scales_u8

                bs_t = torch.from_numpy(np.ascontiguousarray(d["block_scale"]))
                ss_t = torch.from_numpy(np.ascontiguousarray(d["super_scale"]))
                bs0 = dequantize_block_scales_u4(bs_t, ss_t, d["num_blocks"]) if is_u4 else dequantize_block_scales_u8(bs_t, ss_t)
                base.block_scale.data.copy_(bs0)
        else:
            base.block_scale.data.copy_(torch.from_numpy(d["block_scale"].astype(np.float32)))
        base.scale_h.data.copy_(torch.from_numpy(d["scale_h"].astype(np.float32)))
        base.scale_g.data.copy_(torch.from_numpy(d["scale_g"].astype(np.float32)))
        if packed and packed_runtime:
            base.register_buffer("packed_e8_points", torch.from_numpy(np.ascontiguousarray(d["q_int8"])))
            base.register_buffer("e8_points", None)
            for idx, sh in enumerate(d.get("extra_shells", [])):
                base.register_buffer(base.extra_packed_e8_points[idx], torch.from_numpy(np.ascontiguousarray(sh["q_data"])))
                base.register_buffer(base.extra_e8_points[idx], None)
                _load_extra_shell_scales(base, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                base.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        else:
            q0 = unpack_int4_nibbles(d["q_int8"], q_shape) if packed else d["q_int8"]
            base.e8_points.copy_(torch.from_numpy((q0.astype(np.float32) * 0.5).astype(np.float16)))
            for idx, sh in enumerate(d.get("extra_shells", [])):
                qs = unpack_int4_nibbles(sh["q_data"], q_shape) if packed else sh["q_data"]
                getattr(base, base.extra_e8_points[idx]).copy_(torch.from_numpy((qs.astype(np.float32) * 0.5).astype(np.float16)))
                _load_extra_shell_scales(base, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                base.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        if d["bias"] is not None and base.bias is not None:
            base.bias.data.copy_(torch.from_numpy(d["bias"].astype(np.float32)))

        signs_in = torch.from_numpy(d["signs_in"].astype(np.float32))
        block_dim = int(d["block_dim"])
        smooth_scales = torch.from_numpy(d["smooth_scales"].astype(np.float32)) if "smooth_scales" in d else None
        return IncoherentE8Linear(base, signs_in=signs_in, block_dim=block_dim, smooth_scales=smooth_scales)

    def add_leech24_linear(self, name: str, layer: Any, pack_int4: bool = False, u8_scales: bool = False, u4_scales: bool = False) -> None:
        """Stores a Leech24PolytopeLinear module in container storage."""
        from weft.e8_polytope import (
            clamp_e8_int4_doubled,
            pack_int4_nibbles,
            quantize_block_scales_u4,
            quantize_block_scales_u8,
        )

        use_pack = bool(pack_int4 or getattr(layer, "pack_int4", False))
        q0 = layer.leech_points.detach().cpu()
        if use_pack:
            q0 = clamp_e8_int4_doubled(q0)
            q_buf = pack_int4_nibbles(np.rint(q0.numpy() * 2.0).astype(np.int8))
        else:
            q_buf = q0.numpy().astype(np.float16)

        extra_shells = []
        for idx, buf_name in enumerate(getattr(layer, "extra_leech_points", [])):
            qs = getattr(layer, buf_name).detach().cpu()
            if use_pack:
                qs = clamp_e8_int4_doubled(qs)
                qs_buf = pack_int4_nibbles(np.rint(qs.numpy() * 2.0).astype(np.int8))
            else:
                qs_buf = qs.numpy().astype(np.float16)
            sh_dict = {
                "q_data": qs_buf,
                "scale_h": layer.extra_scale_h[idx].detach().cpu().numpy().astype(np.float16),
            }
            if u4_scales:
                bs_q, ss = quantize_block_scales_u4(layer.extra_block_scale[idx].detach().cpu())
                sh_dict["block_scale"] = bs_q.numpy().astype(np.uint8)
                sh_dict["super_scale"] = ss.numpy().astype(np.float16)
            elif u8_scales:
                bs_u8, ss = quantize_block_scales_u8(layer.extra_block_scale[idx].detach().cpu())
                sh_dict["block_scale"] = bs_u8.numpy().astype(np.uint8)
                sh_dict["super_scale"] = ss.numpy().astype(np.float16)
            else:
                sh_dict["block_scale"] = layer.extra_block_scale[idx].detach().cpu().numpy().astype(np.float16)
            extra_shells.append(sh_dict)

        entry = {
            "kind": "leech24_polytope",
            "in_features": int(layer.in_features),
            "out_features": int(layer.out_features),
            "num_blocks": int(layer.num_blocks),
            "num_shells": int(getattr(layer, "num_shells", 1 + len(extra_shells))),
            "packed_int4": use_pack,
            "q_shape": [int(layer.out_features), int(layer.num_blocks), 24],
            "q_int8": q_buf,
            "scale_h": layer.scale_h.detach().cpu().numpy().astype(np.float16),
            "scale_g": layer.scale_g.detach().cpu().numpy().astype(np.float16),
            "extra_shells": extra_shells,
            "u4_scales": bool(u4_scales),
            "bias": layer.bias.detach().cpu().numpy().astype(np.float16) if layer.bias is not None else None,
        }
        if u4_scales:
            bs_q, ss = quantize_block_scales_u4(layer.block_scale.detach().cpu())
            entry["block_scale"] = bs_q.numpy().astype(np.uint8)
            entry["super_scale"] = ss.numpy().astype(np.float16)
        elif u8_scales:
            bs_u8, ss = quantize_block_scales_u8(layer.block_scale.detach().cpu())
            entry["block_scale"] = bs_u8.numpy().astype(np.uint8)
            entry["super_scale"] = ss.numpy().astype(np.float16)
        else:
            entry["block_scale"] = layer.block_scale.detach().cpu().numpy().astype(np.float16)
        self.e8_layers[name] = entry

    def get_leech24_linear(self, name: str, packed_runtime: bool = False):
        """Instantiates and populates a Leech24PolytopeLinear (or IncoherentLeech24Linear) module."""
        from weft.e8_polytope import unpack_int4_nibbles
        from weft.leech_polytope import Leech24PolytopeLinear

        d = self.e8_layers[name]
        if d.get("kind") == "leech24_incoherent":
            return self.get_incoherent_leech24_linear(name, packed_runtime=packed_runtime)
        if d.get("kind") == "e8_1bpw":
            return self.get_e8_1bpw_linear(name)
        if d.get("kind") == "e8_1bpw_incoherent":
            return self.get_incoherent_e8_1bpw_linear(name)
        packed = bool(d.get("packed_int4", False))
        num_shells = int(d.get("num_shells", 1))
        q_shape = tuple(d.get("q_shape", (d["out_features"], d["num_blocks"], 24)))
        layer = Leech24PolytopeLinear(
            in_features=d["in_features"],
            out_features=d["out_features"],
            bias=d["bias"] is not None,
            num_shells=num_shells,
            pack_int4=packed,
        )
        is_u4 = bool(d.get("u4_scales", False))
        if is_u4 and packed_runtime:
            layer.u4_scales = True
        if "super_scale" in d:
            if packed_runtime:
                layer.register_buffer("bs_u8", torch.from_numpy(np.ascontiguousarray(d["block_scale"])))
                layer.register_buffer("super_scale", torch.from_numpy(np.ascontiguousarray(d["super_scale"])))
                layer.register_parameter("block_scale", None)
            else:
                from weft.e8_polytope import dequantize_block_scales_u4, dequantize_block_scales_u8

                bs_t = torch.from_numpy(np.ascontiguousarray(d["block_scale"]))
                ss_t = torch.from_numpy(np.ascontiguousarray(d["super_scale"]))
                bs0 = dequantize_block_scales_u4(bs_t, ss_t, d["num_blocks"]) if is_u4 else dequantize_block_scales_u8(bs_t, ss_t)
                layer.block_scale.data.copy_(bs0)
        else:
            layer.block_scale.data.copy_(torch.from_numpy(d["block_scale"].astype(np.float32)))
        layer.scale_h.data.copy_(torch.from_numpy(d["scale_h"].astype(np.float32)))
        layer.scale_g.data.copy_(torch.from_numpy(d["scale_g"].astype(np.float32)))
        if packed and packed_runtime:
            layer.register_buffer("packed_leech_points", torch.from_numpy(np.ascontiguousarray(d["q_int8"])))
            layer.register_buffer("leech_points", None)
            for idx, sh in enumerate(d.get("extra_shells", [])):
                layer.register_buffer(layer.extra_packed_leech_points[idx], torch.from_numpy(np.ascontiguousarray(sh["q_data"])))
                layer.register_buffer(layer.extra_leech_points[idx], None)
                _load_extra_shell_scales(layer, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                layer.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        else:
            if packed:
                q0 = (unpack_int4_nibbles(d["q_int8"], q_shape).astype(np.float32) * 0.5).astype(np.float16)
            else:
                q0 = d["q_int8"].astype(np.float16)
            layer.leech_points.copy_(torch.from_numpy(q0))
            for idx, sh in enumerate(d.get("extra_shells", [])):
                if packed:
                    qs = (unpack_int4_nibbles(sh["q_data"], q_shape).astype(np.float32) * 0.5).astype(np.float16)
                else:
                    qs = sh["q_data"].astype(np.float16)
                getattr(layer, layer.extra_leech_points[idx]).copy_(torch.from_numpy(qs))
                _load_extra_shell_scales(layer, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                layer.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        if d["bias"] is not None and layer.bias is not None:
            layer.bias.data.copy_(torch.from_numpy(d["bias"].astype(np.float32)))
        return layer

    def add_incoherent_leech24_linear(self, name: str, layer: Any, pack_int4: bool = False, u8_scales: bool = False, u4_scales: bool = False) -> None:
        """Stores an IncoherentLeech24Linear module (base_l24 + Rademacher signs + block_dim)."""
        self.add_leech24_linear(name, layer.base_l24, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
        self.e8_layers[name]["kind"] = "leech24_incoherent"
        self.e8_layers[name]["signs_in"] = layer.signs_in.detach().cpu().numpy().astype(np.int8)
        self.e8_layers[name]["block_dim"] = int(layer.block_dim)
        if getattr(layer, "smooth_scales", None) is not None:
            self.e8_layers[name]["smooth_scales"] = layer.smooth_scales.detach().cpu().numpy().astype(np.float16)

    def get_incoherent_leech24_linear(self, name: str, packed_runtime: bool = False):
        """Instantiates and populates an IncoherentLeech24Linear module from container storage."""
        from weft.e8_polytope import unpack_int4_nibbles
        from weft.leech_polytope import IncoherentLeech24Linear, Leech24PolytopeLinear

        d = self.e8_layers[name]
        packed = bool(d.get("packed_int4", False))
        num_shells = int(d.get("num_shells", 1))
        q_shape = tuple(d.get("q_shape", (d["out_features"], d["num_blocks"], 24)))
        base = Leech24PolytopeLinear(
            in_features=d["in_features"],
            out_features=d["out_features"],
            bias=d["bias"] is not None,
            num_shells=num_shells,
            pack_int4=packed,
        )
        is_u4 = bool(d.get("u4_scales", False))
        if is_u4 and packed_runtime:
            base.u4_scales = True
        if "super_scale" in d:
            if packed_runtime:
                base.register_buffer("bs_u8", torch.from_numpy(np.ascontiguousarray(d["block_scale"])))
                base.register_buffer("super_scale", torch.from_numpy(np.ascontiguousarray(d["super_scale"])))
                base.register_parameter("block_scale", None)
            else:
                from weft.e8_polytope import dequantize_block_scales_u4, dequantize_block_scales_u8

                bs_t = torch.from_numpy(np.ascontiguousarray(d["block_scale"]))
                ss_t = torch.from_numpy(np.ascontiguousarray(d["super_scale"]))
                bs0 = dequantize_block_scales_u4(bs_t, ss_t, d["num_blocks"]) if is_u4 else dequantize_block_scales_u8(bs_t, ss_t)
                base.block_scale.data.copy_(bs0)
        else:
            base.block_scale.data.copy_(torch.from_numpy(d["block_scale"].astype(np.float32)))
        base.scale_h.data.copy_(torch.from_numpy(d["scale_h"].astype(np.float32)))
        base.scale_g.data.copy_(torch.from_numpy(d["scale_g"].astype(np.float32)))
        if packed and packed_runtime:
            base.register_buffer("packed_leech_points", torch.from_numpy(np.ascontiguousarray(d["q_int8"])))
            base.register_buffer("leech_points", None)
            for idx, sh in enumerate(d.get("extra_shells", [])):
                base.register_buffer(base.extra_packed_leech_points[idx], torch.from_numpy(np.ascontiguousarray(sh["q_data"])))
                base.register_buffer(base.extra_leech_points[idx], None)
                _load_extra_shell_scales(base, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                base.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        else:
            if packed:
                q0 = (unpack_int4_nibbles(d["q_int8"], q_shape).astype(np.float32) * 0.5).astype(np.float16)
            else:
                q0 = d["q_int8"].astype(np.float16)
            base.leech_points.copy_(torch.from_numpy(q0))
            for idx, sh in enumerate(d.get("extra_shells", [])):
                if packed:
                    qs = (unpack_int4_nibbles(sh["q_data"], q_shape).astype(np.float32) * 0.5).astype(np.float16)
                else:
                    qs = sh["q_data"].astype(np.float16)
                getattr(base, base.extra_leech_points[idx]).copy_(torch.from_numpy(qs))
                _load_extra_shell_scales(base, idx, sh, d["num_blocks"], is_u4, packed_runtime)
                base.extra_scale_h[idx].data.copy_(torch.from_numpy(sh["scale_h"].astype(np.float32)))
        if d["bias"] is not None and base.bias is not None:
            base.bias.data.copy_(torch.from_numpy(d["bias"].astype(np.float32)))

        signs_in = torch.from_numpy(d["signs_in"].astype(np.float32))
        block_dim = int(d["block_dim"])
        smooth_scales = torch.from_numpy(d["smooth_scales"].astype(np.float32)) if "smooth_scales" in d else None
        return IncoherentLeech24Linear(base, signs_in=signs_in, block_dim=block_dim, smooth_scales=smooth_scales)

    def add_e8_1bpw_linear(self, name: str, layer: Any) -> None:
        """Stores an E8Codebook1BPWLinear module (~2.0 BPW per shell) in container storage."""
        extra_shells = []
        for idx in range(len(getattr(layer, "extra_root_idx", []))):
            extra_shells.append(
                {
                    "q_data": getattr(layer, layer.extra_root_idx[idx]).detach().cpu().numpy().astype(np.uint8),
                    "block_scale": getattr(layer, layer.extra_bs_u8[idx]).detach().cpu().numpy().astype(np.uint8),
                    "super_scale": getattr(layer, layer.extra_super_scale[idx]).detach().cpu().numpy().astype(np.float16),
                    "scale_h": layer.extra_scale_h[idx].detach().cpu().numpy().astype(np.float16),
                }
            )
        self.e8_layers[name] = {
            "kind": "e8_1bpw",
            "in_features": int(layer.in_features),
            "out_features": int(layer.out_features),
            "num_blocks": int(layer.num_blocks),
            "num_shells": int(getattr(layer, "num_shells", 1 + len(extra_shells))),
            "packed_int4": False,
            "q_shape": [int(layer.out_features), int(layer.num_blocks)],
            "q_int8": layer.root_idx.detach().cpu().numpy().astype(np.uint8),
            "block_scale": layer.bs_u8.detach().cpu().numpy().astype(np.uint8),
            "super_scale": layer.super_scale.detach().cpu().numpy().astype(np.float16),
            "scale_h": layer.scale_h.detach().cpu().numpy().astype(np.float16),
            "scale_g": layer.scale_g.detach().cpu().numpy().astype(np.float16),
            "extra_shells": extra_shells,
            "u4_scales": bool(getattr(layer, "u4_scales", False)),
            "bias": layer.bias.detach().cpu().numpy().astype(np.float16) if layer.bias is not None else None,
        }

    def get_e8_1bpw_linear(self, name: str):
        """Instantiates and populates an E8Codebook1BPWLinear (or IncoherentE8_1BPWLinear) module."""
        from weft.e8_polytope import E8Codebook1BPWLinear

        d = self.e8_layers[name]
        if d.get("kind") == "e8_1bpw_incoherent":
            return self.get_incoherent_e8_1bpw_linear(name)
        num_shells = int(d.get("num_shells", 1))
        u4_scales = bool(d.get("u4_scales", False))
        layer = E8Codebook1BPWLinear(
            in_features=d["in_features"],
            out_features=d["out_features"],
            bias=d["bias"] is not None,
            num_shells=num_shells,
            u4_scales=u4_scales,
        )
        layer.register_buffer("root_idx", torch.from_numpy(np.ascontiguousarray(d["q_int8"])))
        layer.register_buffer("bs_u8", torch.from_numpy(np.ascontiguousarray(d["block_scale"])))
        layer.register_buffer("super_scale", torch.from_numpy(np.ascontiguousarray(d["super_scale"])))
        layer.scale_h.data = torch.from_numpy(d["scale_h"].astype(np.float32))
        layer.scale_g.data = torch.from_numpy(d["scale_g"].astype(np.float32))
        for idx, sh in enumerate(d.get("extra_shells", [])):
            layer.register_buffer(layer.extra_root_idx[idx], torch.from_numpy(np.ascontiguousarray(sh["q_data"])))
            layer.register_buffer(layer.extra_bs_u8[idx], torch.from_numpy(np.ascontiguousarray(sh["block_scale"])))
            layer.register_buffer(layer.extra_super_scale[idx], torch.from_numpy(np.ascontiguousarray(sh["super_scale"])))
            layer.extra_scale_h[idx].data = torch.from_numpy(sh["scale_h"].astype(np.float32))
        if d["bias"] is not None and layer.bias is not None:
            layer.bias.data.copy_(torch.from_numpy(d["bias"].astype(np.float32)))
        return layer

    def add_incoherent_e8_1bpw_linear(self, name: str, layer: Any) -> None:
        """Stores an IncoherentE8_1BPWLinear module in container storage."""
        self.add_e8_1bpw_linear(name, layer.base_1bpw)
        self.e8_layers[name]["kind"] = "e8_1bpw_incoherent"
        self.e8_layers[name]["signs_in"] = layer.signs_in.detach().cpu().numpy().astype(np.int8)
        self.e8_layers[name]["block_dim"] = int(layer.block_dim)
        if getattr(layer, "smooth_scales", None) is not None:
            self.e8_layers[name]["smooth_scales"] = layer.smooth_scales.detach().cpu().numpy().astype(np.float16)

    def get_incoherent_e8_1bpw_linear(self, name: str):
        """Instantiates and populates an IncoherentE8_1BPWLinear module from container storage."""
        from weft.e8_polytope import E8Codebook1BPWLinear, IncoherentE8_1BPWLinear

        d = self.e8_layers[name]
        num_shells = int(d.get("num_shells", 1))
        u4_scales = bool(d.get("u4_scales", False))
        base = E8Codebook1BPWLinear(
            in_features=d["in_features"],
            out_features=d["out_features"],
            bias=d["bias"] is not None,
            num_shells=num_shells,
            u4_scales=u4_scales,
        )
        base.register_buffer("root_idx", torch.from_numpy(np.ascontiguousarray(d["q_int8"])))
        base.register_buffer("bs_u8", torch.from_numpy(np.ascontiguousarray(d["block_scale"])))
        base.register_buffer("super_scale", torch.from_numpy(np.ascontiguousarray(d["super_scale"])))
        base.scale_h.data = torch.from_numpy(d["scale_h"].astype(np.float32))
        base.scale_g.data = torch.from_numpy(d["scale_g"].astype(np.float32))
        for idx, sh in enumerate(d.get("extra_shells", [])):
            base.register_buffer(base.extra_root_idx[idx], torch.from_numpy(np.ascontiguousarray(sh["q_data"])))
            base.register_buffer(base.extra_bs_u8[idx], torch.from_numpy(np.ascontiguousarray(sh["block_scale"])))
            base.register_buffer(base.extra_super_scale[idx], torch.from_numpy(np.ascontiguousarray(sh["super_scale"])))
            base.extra_scale_h[idx].data = torch.from_numpy(sh["scale_h"].astype(np.float32))
        if d["bias"] is not None and base.bias is not None:
            base.bias.data.copy_(torch.from_numpy(d["bias"].astype(np.float32)))
        signs_in = torch.from_numpy(d["signs_in"].astype(np.float32))
        block_dim = int(d["block_dim"])
        smooth_scales = torch.from_numpy(d["smooth_scales"].astype(np.float32)) if "smooth_scales" in d else None
        return IncoherentE8_1BPWLinear(base, signs_in=signs_in, block_dim=block_dim, smooth_scales=smooth_scales)

    def add_dense_tensor(
        self,
        name: str,
        tensor,
        quantize_int8: bool = False,
        quantize_int4: bool = False,
        quantize_pq: bool = False,
        pq_subdim: int = 32,
    ) -> None:
        """Stores a tensor un-factorized as float16, row-wise int8, packed row-wise int4, or Product-Quantized (PQ)."""
        if isinstance(tensor, torch.Tensor):
            arr = tensor.detach().cpu().float().numpy()
        else:
            arr = np.asarray(tensor, dtype=np.float32)
        if quantize_pq and arr.ndim == 2 and arr.shape[0] >= 1024 and arr.shape[1] >= pq_subdim and arr.shape[1] % pq_subdim == 0:
            codes0, cent0, codes1, cent1 = quantize_embedding_rvq(arr, subdim=pq_subdim)
            self.dense[name] = codes0
            self.dense[f"{name}.__pq_centroids__"] = cent0
            self.dense[f"{name}.__rvq_codes1__"] = codes1
            self.dense[f"{name}.__rvq_cent1__"] = cent1
        elif quantize_int4 and arr.ndim == 2 and arr.size % 2 == 0:
            from weft.e8_polytope import pack_int4_nibbles

            row_max = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True), 1e-8)
            scale = (row_max / 7.0).astype(np.float16)
            q = np.clip(np.rint(arr / scale.astype(np.float32)), -7, 7).astype(np.int8)
            self.dense[name] = pack_int4_nibbles(q)
            self.dense[f"{name}.__i4scale__"] = scale
            self.dense[f"{name}.__i4shape__"] = np.array(arr.shape, dtype=np.int64)
        elif quantize_int8 and arr.ndim == 2:
            row_max = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True), 1e-8)
            scale = (row_max / 127.0).astype(np.float16)
            q = np.clip(np.rint(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)
            self.dense[name] = q
            self.dense[f"{name}.__i8scale__"] = scale
        else:
            self.dense[name] = arr.astype(np.float16)

    def add_subbit_linear(self, name: str, layer: WeftSubBitLinear):
        """
        Registers a WeftSubBitLinear module into the container.
        """
        paths_data = []
        for p in range(layer.num_paths):
            paths_data.append({
                "u_packed": layer.u_packed[p].detach().cpu().numpy().astype(np.uint32),
                "v_packed": layer.v_packed[p].detach().cpu().numpy().astype(np.uint32),
                "scale_h": layer.scale_h[p].detach().cpu().numpy().astype(np.float16),
                "scale_l": layer.scale_l[p].detach().cpu().numpy().astype(np.float16),
                "scale_g": layer.scale_g[p].detach().cpu().numpy().astype(np.float16),
            })

        bias_data = layer.bias.detach().cpu().numpy().astype(np.float16) if layer.bias is not None else None

        self.tensors[name] = {
            "in_features": layer.in_features,
            "out_features": layer.out_features,
            "rank": layer.rank,
            "num_paths": layer.num_paths,
            "paths": paths_data,
            "bias": bias_data,
        }

    def get_subbit_linear(self, name: str) -> WeftSubBitLinear:
        """
        Instantiates and populates a WeftSubBitLinear module from container storage.
        """
        tdata = self.tensors[name]
        layer = WeftSubBitLinear(
            in_features=tdata["in_features"],
            out_features=tdata["out_features"],
            rank=tdata["rank"],
            num_paths=tdata["num_paths"],
            bias=tdata["bias"] is not None,
        )
        for p in range(tdata["num_paths"]):
            layer.u_packed[p].data.copy_(torch.from_numpy(tdata["paths"][p]["u_packed"].astype(np.int32)))
            layer.v_packed[p].data.copy_(torch.from_numpy(tdata["paths"][p]["v_packed"].astype(np.int32)))
            layer.scale_h[p].data.copy_(torch.from_numpy(tdata["paths"][p]["scale_h"]))
            layer.scale_l[p].data.copy_(torch.from_numpy(tdata["paths"][p]["scale_l"]))
            layer.scale_g[p].data.copy_(torch.from_numpy(tdata["paths"][p]["scale_g"]))

        if tdata["bias"] is not None:
            layer.bias.data.copy_(torch.from_numpy(tdata["bias"]))

        return layer

    def save(self, filepath: str, compress_entropy: bool = False):
        """
        Serializes the model to a .weft binary file.
        """
        meta_json = json.dumps(self.metadata).encode("utf-8")
        meta_len = len(meta_json)

        body_stream = io.BytesIO()
        table = []

        for name, tdata in self.tensors.items():
            entry = {
                "name": name,
                "in_features": tdata["in_features"],
                "out_features": tdata["out_features"],
                "rank": tdata["rank"],
                "num_paths": tdata["num_paths"],
                "has_bias": tdata["bias"] is not None,
                "paths": []
            }
            for p in range(tdata["num_paths"]):
                p_info = {}
                for key in ["u_packed", "v_packed", "scale_h", "scale_l", "scale_g"]:
                    arr = tdata["paths"][p][key]
                    raw_bytes = arr.tobytes()
                    if compress_entropy:
                        compressed = zlib.compress(raw_bytes, level=6)
                        offset = body_stream.tell()
                        body_stream.write(compressed)
                        p_info[key] = {
                            "offset": offset,
                            "length": len(compressed),
                            "raw_len": len(raw_bytes),
                            "compressed": True,
                            "dtype": str(arr.dtype),
                            "shape": list(arr.shape),
                        }
                    else:
                        offset = body_stream.tell()
                        body_stream.write(raw_bytes)
                        p_info[key] = {
                            "offset": offset,
                            "length": len(raw_bytes),
                            "raw_len": len(raw_bytes),
                            "compressed": False,
                            "dtype": str(arr.dtype),
                            "shape": list(arr.shape),
                        }
                entry["paths"].append(p_info)

            if tdata["bias"] is not None:
                arr = tdata["bias"]
                raw_bytes = arr.tobytes()
                offset = body_stream.tell()
                body_stream.write(raw_bytes)
                entry["bias_info"] = {
                    "offset": offset,
                    "length": len(raw_bytes),
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                }
            table.append(entry)

        for name, arr in self.dense.items():
            raw_bytes = np.ascontiguousarray(arr).tobytes()
            offset = body_stream.tell()
            body_stream.write(raw_bytes)
            table.append({
                "kind": "dense",
                "name": name,
                "offset": offset,
                "length": len(raw_bytes),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            })

        for name, edata in self.e8_layers.items():
            e_entry = {
                "kind": edata.get("kind", "e8_polytope"),
                "name": name,
                "in_features": edata["in_features"],
                "out_features": edata["out_features"],
                "num_blocks": edata["num_blocks"],
                "num_shells": edata.get("num_shells", 1),
                "packed_int4": bool(edata.get("packed_int4", False)),
                "u4_scales": bool(edata.get("u4_scales", False)),
                "q_shape": edata.get("q_shape", [edata["out_features"], edata["num_blocks"], 8]),
                "has_bias": edata["bias"] is not None,
                "buffers": {},
                "extra_shells": [],
            }
            if "block_dim" in edata:
                e_entry["block_dim"] = int(edata["block_dim"])
            buf_keys = ["q_int8", "block_scale", "scale_h", "scale_g"]
            if "signs_in" in edata:
                buf_keys.append("signs_in")
            if "smooth_scales" in edata:
                buf_keys.append("smooth_scales")
            if "super_scale" in edata:
                buf_keys.append("super_scale")
            for key in buf_keys:
                arr = np.ascontiguousarray(edata[key])
                raw_bytes = arr.tobytes()
                if compress_entropy:
                    comp_bytes = zlib.compress(raw_bytes, level=6)
                    if len(comp_bytes) < len(raw_bytes):
                        offset = body_stream.tell()
                        body_stream.write(comp_bytes)
                        e_entry["buffers"][key] = {
                            "offset": offset,
                            "length": len(comp_bytes),
                            "compressed": True,
                            "dtype": str(arr.dtype),
                            "shape": list(arr.shape),
                        }
                        continue
                offset = body_stream.tell()
                body_stream.write(raw_bytes)
                e_entry["buffers"][key] = {
                    "offset": offset,
                    "length": len(raw_bytes),
                    "compressed": False,
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                }
            for sh in edata.get("extra_shells", []):
                sh_info = {}
                for skey in ["q_data", "block_scale", "scale_h", "super_scale"]:
                    if skey not in sh:
                        continue
                    arr = np.ascontiguousarray(sh[skey])
                    raw_bytes = arr.tobytes()
                    if compress_entropy:
                        comp_bytes = zlib.compress(raw_bytes, level=6)
                        if len(comp_bytes) < len(raw_bytes):
                            offset = body_stream.tell()
                            body_stream.write(comp_bytes)
                            sh_info[skey] = {
                                "offset": offset,
                                "length": len(comp_bytes),
                                "compressed": True,
                                "dtype": str(arr.dtype),
                                "shape": list(arr.shape),
                            }
                            continue
                    offset = body_stream.tell()
                    body_stream.write(raw_bytes)
                    sh_info[skey] = {
                        "offset": offset,
                        "length": len(raw_bytes),
                        "compressed": False,
                        "dtype": str(arr.dtype),
                        "shape": list(arr.shape),
                    }
                e_entry["extra_shells"].append(sh_info)
            if edata["bias"] is not None:
                arr = np.ascontiguousarray(edata["bias"])
                raw_bytes = arr.tobytes()
                offset = body_stream.tell()
                body_stream.write(raw_bytes)
                e_entry["bias_info"] = {
                    "offset": offset,
                    "length": len(raw_bytes),
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                }
            table.append(e_entry)

        table_json = json.dumps(table).encode("utf-8")
        table_len = len(table_json)

        total_params = sum(
            t["in_features"] * t["out_features"] for t in self.tensors.values()
        ) + sum(e["in_features"] * e["out_features"] for e in self.e8_layers.values())
        # CRC32 of the payload (zero-extended into the 64-bit header field). Verified on load.
        checksum = zlib.crc32(body_stream.getvalue()) & 0xFFFFFFFF

        header = HEADER_STRUCT.pack(
            WEFT_MAGIC,
            WEFT_VERSION_MAJOR,
            WEFT_VERSION_MINOR,
            HEADER_STRUCT.size + meta_len + 4 + table_len,
            meta_len,
            len(self.tensors),
            self.metadata.get("hidden_size", 4096),
            self.metadata.get("vocab_size", 32000),
            0,
            total_params,
            checksum,
            b"\x00" * 16,
        )

        with open(filepath, "wb") as f:
            f.write(header)
            f.write(meta_json)
            f.write(struct.pack("<I", table_len))
            f.write(table_json)
            f.write(body_stream.getvalue())

    @classmethod
    def load(
        cls,
        filepath: str,
        keep_packed_embeddings: bool = False,
        verify_checksum: bool = True,
    ) -> "WeftModelContainer":
        """
        Loads a .weft binary model file.
        """
        import mmap

        mm = None
        f = open(filepath, "rb")
        try:
            header_bytes = f.read(HEADER_STRUCT.size)
            (
                magic,
                major,
                minor,
                payload_offset,
                meta_len,
                num_layers,
                hidden_size,
                vocab_size,
                _,
                total_params,
                checksum,
                _,
            ) = HEADER_STRUCT.unpack(header_bytes)

            if magic != WEFT_MAGIC:
                raise ValueError(f"Invalid magic header: {magic!r}")
            meta_json = f.read(meta_len)
            metadata = json.loads(meta_json.decode("utf-8"))

            (table_len,) = struct.unpack("<I", f.read(4))
            table_json = f.read(table_len)
            table = json.loads(table_json.decode("utf-8"))
            payload_start = f.tell()

            if verify_checksum:
                raw_payload = f.read()
                base_off = 0
                if minor >= 1:
                    actual = zlib.crc32(raw_payload) & 0xFFFFFFFF
                    if actual != checksum:
                        raise ValueError(
                            f"Payload checksum mismatch in {filepath}: header has {checksum:#x}, payload is {actual:#x}"
                        )
            else:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                raw_payload = mm
                base_off = payload_start

            container = cls(metadata=metadata)

            # Parallel zlib decompression across all compressed buffers (releases GIL)
            comp_tasks: list[tuple[int, int]] = []
            for entry in table:
                if entry.get("kind") in ("e8_polytope", "e8_incoherent", "leech24_polytope", "leech24_incoherent", "e8_1bpw", "e8_1bpw_incoherent"):
                    for info in entry.get("buffers", {}).values():
                        if info.get("compressed"):
                            comp_tasks.append((info["offset"], info["length"]))
                    for sh in entry.get("extra_shells", []):
                        for info in sh.values():
                            if info.get("compressed"):
                                comp_tasks.append((info["offset"], info["length"]))
                elif entry.get("kind") != "dense":
                    for p_info in entry.get("paths", []):
                        for key in ("U", "S", "V"):
                            info = p_info.get(key)
                            if info and info.get("compressed"):
                                comp_tasks.append((info["offset"], info["length"]))

            decompressed_cache: dict[tuple[int, int], bytes] = {}
            if comp_tasks:
                from concurrent.futures import ThreadPoolExecutor
                import os

                max_w = min(8, os.cpu_count() or 4, len(comp_tasks))
                if max_w > 1:
                    def _decomp(span: tuple[int, int]) -> tuple[tuple[int, int], bytearray]:
                        off, ln = span
                        return span, bytearray(zlib.decompress(raw_payload[base_off + off: base_off + off + ln]))

                    with ThreadPoolExecutor(max_workers=max_w) as pool:
                        for span, raw_b in pool.map(_decomp, comp_tasks):
                            decompressed_cache[span] = raw_b

            def _get_chunk(info: dict) -> bytes | bytearray:
                span = (info["offset"], info["length"])
                if span in decompressed_cache:
                    return decompressed_cache[span]
                chunk = raw_payload[base_off + span[0]: base_off + span[0] + span[1]]
                return bytearray(zlib.decompress(chunk)) if info.get("compressed") else chunk

            for entry in table:
                name = entry["name"]
                if entry.get("kind") == "dense":
                    chunk = raw_payload[base_off + entry["offset"]: base_off + entry["offset"] + entry["length"]]
                    container.dense[name] = np.frombuffer(chunk, dtype=np.dtype(entry["dtype"])).reshape(entry["shape"]).copy()
                    continue
                if entry.get("kind") in ("e8_polytope", "e8_incoherent", "leech24_polytope", "leech24_incoherent", "e8_1bpw", "e8_1bpw_incoherent"):
                    bufs = {}
                    for key, info in entry["buffers"].items():
                        chunk = _get_chunk(info)
                        arr = np.frombuffer(chunk, dtype=np.dtype(info["dtype"])).reshape(info["shape"])
                        bufs[key] = arr if info.get("compressed") else arr.copy()
                    extra_shells = []
                    for sh in entry.get("extra_shells", []):
                        sh_bufs = {}
                        for skey, info in sh.items():
                            chunk = _get_chunk(info)
                            arr = np.frombuffer(chunk, dtype=np.dtype(info["dtype"])).reshape(info["shape"])
                            sh_bufs[skey] = arr if info.get("compressed") else arr.copy()
                        extra_shells.append(sh_bufs)
                    bias_data = None
                    if entry.get("has_bias"):
                        b_info = entry["bias_info"]
                        chunk = raw_payload[base_off + b_info["offset"]: base_off + b_info["offset"] + b_info["length"]]
                        bias_data = np.frombuffer(chunk, dtype=np.dtype(b_info["dtype"])).reshape(b_info["shape"]).copy()
                    container.e8_layers[name] = {
                        "kind": entry.get("kind", "e8_polytope"),
                        "in_features": entry["in_features"],
                        "out_features": entry["out_features"],
                        "num_blocks": entry["num_blocks"],
                        "num_shells": entry.get("num_shells", 1),
                        "packed_int4": bool(entry.get("packed_int4", False)),
                        "u4_scales": bool(entry.get("u4_scales", False)),
                        "q_shape": entry.get("q_shape", [entry["out_features"], entry["num_blocks"], 8]),
                        **bufs,
                        "extra_shells": extra_shells,
                        "bias": bias_data,
                    }
                    if "block_dim" in entry:
                        container.e8_layers[name]["block_dim"] = int(entry["block_dim"])
                    continue
                in_features = entry["in_features"]
                out_features = entry["out_features"]
                rank = entry["rank"]
                num_paths = entry["num_paths"]

                paths_data = []
                for p in range(num_paths):
                    p_info = entry["paths"][p]
                    path_dict = {}
                    for key in ["u_packed", "v_packed", "scale_h", "scale_l", "scale_g"]:
                        info = p_info[key]
                        chunk = raw_payload[base_off + info["offset"]: base_off + info["offset"] + info["length"]]
                        if info["compressed"]:
                            chunk = zlib.decompress(chunk)
                        arr = np.frombuffer(chunk, dtype=np.dtype(info["dtype"])).reshape(info["shape"]).copy()
                        path_dict[key] = arr
                    paths_data.append(path_dict)

                bias_data = None
                if entry["has_bias"]:
                    b_info = entry["bias_info"]
                    chunk = raw_payload[base_off + b_info["offset"]: base_off + b_info["offset"] + b_info["length"]]
                    bias_data = np.frombuffer(chunk, dtype=np.dtype(b_info["dtype"])).reshape(b_info["shape"]).copy()

                container.tensors[name] = {
                    "in_features": in_features,
                    "out_features": out_features,
                    "rank": rank,
                    "num_paths": num_paths,
                    "paths": paths_data,
                    "bias": bias_data,
                }

            if not keep_packed_embeddings:
                pq_keys = [k for k in container.dense if k.endswith(".__pq_centroids__")]
                for pk in pq_keys:
                    base_k = pk[: -len(".__pq_centroids__")]
                    centroids = container.dense.pop(pk)
                    codes1 = container.dense.pop(f"{base_k}.__rvq_codes1__", None)
                    cent1 = container.dense.pop(f"{base_k}.__rvq_cent1__", None)
                    if base_k in container.dense:
                        if codes1 is not None and cent1 is not None:
                            container.dense[base_k] = dequantize_embedding_rvq(container.dense[base_k], centroids, codes1, cent1)
                        else:
                            container.dense[base_k] = dequantize_embedding_pq(container.dense[base_k], centroids)

                scale4_keys = [k for k in container.dense if k.endswith(".__i4scale__")]
                for sk in scale4_keys:
                    base_k = sk[: -len(".__i4scale__")]
                    scale = container.dense.pop(sk)
                    shape = tuple(int(x) for x in container.dense.pop(f"{base_k}.__i4shape__"))
                    if base_k in container.dense:
                        from weft.e8_polytope import unpack_int4_nibbles

                        q = unpack_int4_nibbles(container.dense[base_k], shape)
                        container.dense[base_k] = (q.astype(np.float32) * scale.astype(np.float32)).astype(np.float16)

                scale_keys = [k for k in container.dense if k.endswith(".__i8scale__")]
                for sk in scale_keys:
                    base_k = sk[: -len(".__i8scale__")]
                    scale = container.dense.pop(sk)
                    if base_k in container.dense:
                        container.dense[base_k] = (container.dense[base_k].astype(np.float32) * scale.astype(np.float32)).astype(np.float16)

            return container
        finally:
            if mm is not None:
                mm.close()
            f.close()
