# Paper #25: Concurrent HTTP Pool, Fused Triton Norms/Activations/i4-Embed & CUDA Graph Lattice Decode

**Volume XLIX — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 infrastructure, Triton kernel, and test-coverage upgrades across `csrc/cli/weft_server.cpp`, `weft/serve_any.py`, `weft/e8_polytope.py`, and `tests/test_triton_cuda_kernels.py`:

1. **`weft_send_all(..., MSG_NOSIGNAL)` Across All Routes (`csrc/cli/weft_server.cpp`)**: Replaced all remaining raw `send(client_socket, ...)` calls with `weft_send_all()` handling `EINTR`, partial writes, and `MSG_NOSIGNAL`.
2. **Thread-Pool HTTP Request Dispatch (`csrc/cli/weft_server.cpp`)**: Enqueued per-connection `read()` and route handling onto `worker_pool` (`weft::WorkStealingPool`) with `std::mutex adapters_mtx` guarding `loaded_adapters`.
3. **Fused Triton `RMSNorm` (`weft/serve_any.py`)**: Added `_try_triton_rms_norm` computing variance, `rsqrt`, `(w + norm_offset)` scaling in a single Triton kernel launch.
4. **Fused Triton SwiGLU / GeGLU (`weft/serve_any.py`)**: Added `_try_triton_gated_mlp` fusing `silu(gate) * up` and `gelu_tanh(gate) * up` into a single kernel.
5. **2-Block `tl.dot` E8 1-BPW Prefill (`weft/e8_polytope.py`)**: Upgraded `_e8_1bpw_gemm_tiled_kernel` to 2-block `16`-wide `tl.dot(..., input_precision="ieee")` (`batch=19` vs `batch=1` max error `4.77e-06` for `u8`, `2.38e-06` for `u4`).
6. **CUDA Graph Lattice Decode Verification (`weft/serve_any.py`)**: Verified exact eager-vs-CUDAGraph token parity on `4L-1024` (`32` tokens):
   - `e8_ldlq` (`packed_runtime=True`): **`269.83 tok/s`** (`3.71 ms/tok`).
   - `leech24_ldlq` (`packed_runtime=True`): **`141.85 tok/s`** (`7.05 ms/tok`).
7. **Triton `i4_scale` Packed Embedding Gather (`weft/serve_any.py`)**: Added `_try_triton_i4_embed` unpacking `uint8` nibble pairs directly into `float32` embeddings without intermediate `lo`/`hi`/`torch.stack` allocations.
8. **Triton & CUDA Graph Regression Suite (`tests/test_triton_cuda_kernels.py`)**: Added automated pytest coverage for `WeftSubBitLinear` (`B=1, 19`), `e8_1bpw` / `e8_packed` / `l24_packed` `batch > 1` parity, Triton `RMSNorm` / `SwiGLU` / `GeGLU` / `i4_embed`, `use_cuda_graph=True` token parity, and `eval_fidelity.evaluate_model_health(..., verify_checksum=False)`.
