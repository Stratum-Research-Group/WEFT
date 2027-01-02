# Volume XLVIII: Static KV-Cache, CUDA Graph Decode, Fused Triton SubBit & OpenMP AVX-512

**Paper #24:** [CUDAGRAPH_STATIC_KV_TRITON_SUBBIT_AND_OMP_AVX512.md](../../papers/CUDAGRAPH_STATIC_KV_TRITON_SUBBIT_AND_OMP_AVX512.md)

## Scope
- Static KV-cache, precomputed RoPE `cos`/`sin` table, `torch.cuda.CUDAGraph` decode capture, and on-device `i4_scale`/`i8_scale` embedding gather in `weft/serve_any.py`.
- Fused Triton `WeftSubBitLinear` bitplane GEMV/GEMM in `weft/format.py` (`4L-1024` CUDA decode: **`780.56 tok/s`**, `1.28 ms/tok`).
- `uint32` packed loads + `tl.dot(..., input_precision="ieee")` in `weft/e8_polytope.py` and `weft/leech_polytope.py`.
- OpenMP parallelization in `csrc/avx512/e8_polytope_avx512.h`.
- `SO_RCVTIMEO`/`SO_SNDTIMEO`, `send_all()`, and `std::from_chars` `Content-Length` hardening in `csrc/cli/weft_server.cpp`.
