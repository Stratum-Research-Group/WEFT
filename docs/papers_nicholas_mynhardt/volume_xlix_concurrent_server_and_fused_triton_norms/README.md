# Volume XLIX: Concurrent HTTP Pool, Fused Triton Norms/Activations/i4-Embed & CUDA Graph Lattice Decode

**Paper #25:** [CONCURRENT_SERVER_FUSED_TRITON_NORMS_AND_LATTICE_CUDAGRAPH.md](../../papers/CONCURRENT_SERVER_FUSED_TRITON_NORMS_AND_LATTICE_CUDAGRAPH.md)

## Scope
- `weft_send_all` + `worker_pool` concurrent dispatch + `adapters_mtx` in `csrc/cli/weft_server.cpp`.
- Fused Triton `RMSNorm`, `SwiGLU`/`GeGLU`, and `i4_embed` in `weft/serve_any.py`.
- 2-block `tl.dot(..., input_precision="ieee")` in `_e8_1bpw_gemm_tiled_kernel` (`weft/e8_polytope.py`).
- `e8_ldlq` (`269.83 tok/s`) and `leech24_ldlq` (`141.85 tok/s`) `4L-1024` CUDA Graph decode parity.
- Automated regression suite in `tests/test_triton_cuda_kernels.py`.
