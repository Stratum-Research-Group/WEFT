# Paper #24: Static KV-Cache, CUDA Graph Decode, Fused Triton SubBit & OpenMP AVX-512

**Volume XLVIII — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 end-to-end performance and reliability upgrades across CUDA decode, Triton bitplane/polytope kernels, AVX-512 CPU inference, and the C++20 HTTP server:

1. **Pre-allocated Static KV-Cache (`weft/serve_any.py`)**: Replaced per-token `torch.cat([ck, k], dim=2)` allocations in `generate()` with pre-allocated `[B, nkv, max_seq, hd]` buffers and in-place `index_copy_(2, pos_t, ...)` updates.
2. **Precomputed RoPE `cos`/`sin` Table (`weft/serve_any.py`)**: Replaced per-layer `arange` / `outer` / `cos` / `sin` allocations with a cached `(max_pos, head_dim)` table (`_get_rope_cos_sin`) and position slicing.
3. **`torch.cuda.CUDAGraph` Decode Capture (`weft/serve_any.py`)**: Captured `_forward_static_decode` in a CUDA Graph for `seq_len == 1` autoregressive decode (`use_cuda_graph=True`), lifting `4L-1024` decode from `114.47 tok/s` to `262.72 tok/s`.
4. **Fused Triton `WeftSubBitLinear` Bitplane Kernels (`weft/format.py`)**: Added `_try_triton_subbit_forward` (`_subbit_v_gemv_kernel`, `_subbit_u_gemv_kernel`, `_subbit_v_gemm_kernel`, `_subbit_u_gemm_kernel` with `tl.dot(..., input_precision="ieee")`), eliminating eager `unpack_bitboard` allocations and `arange`/`>>`/`&` ops on CUDA. Combined with `CUDAGraph`, `4L-1024` CUDA decode reached **`780.56 tok/s`** (`1.28 ms/tok`, **`29.7x`** over the `26.26 tok/s` baseline).
5. **`uint32` Packed Loads & `tl.dot` in Triton Prefill (`weft/e8_polytope.py`, `weft/leech_polytope.py`)**: Upgraded `_e8_packed_u8_gemm_tiled_kernel` and `_l24_packed_u8_kernel` to `int32` 4-byte word loads and `tl.dot(..., input_precision="ieee")`, verified on CUDA (`batch=19` vs `batch=1`, `max_err <= 2.67e-05`).
6. **OpenMP Row-Sharding in AVX-512 Kernel (`csrc/avx512/e8_polytope_avx512.h`)**: Added `#pragma omp parallel for schedule(static) if (d_out * num_blocks >= 4096)` across `d_out` in `e8_polytope_forward`, `e8_polytope_packed4_forward`, and `e8_polytope_packed4_scaled_forward_impl<SCALE_MODE>`.
7. **On-Device Packed Embedding Gather (`weft/serve_any.py`)**: Cached `_i4_cols` and removed `.cpu()` / `.item()` from `i4_scale` / `i8_scale` embedding gathers.
8. **HTTP Socket & `Content-Length` Hardening (`csrc/cli/weft_server.cpp`)**: Added 30s `SO_RCVTIMEO`/`SO_SNDTIMEO`, `send_all()` partial-write handling, and `std::from_chars` bounds-checked `Content-Length` parsing.

---

## Benchmarks & Verification

| Configuration (`4L-1024` CUDA decode, 32 tokens) | Throughput | Latency |
| :--- | ---: | ---: |
| Baseline (CPU `self.dense` copy per token) | `26.26 tok/s` | `38.08 ms/tok` |
| + `to()` dense residency & layer spec cache | `114.47 tok/s` | `8.74 ms/tok` |
| + Static KV-cache, RoPE table & `CUDAGraph` | `262.72 tok/s` | `3.81 ms/tok` |
| + Fused Triton `WeftSubBitLinear` (`tl.dot` + split-K) | **`780.56 tok/s`** | **`1.28 ms/tok`** |
