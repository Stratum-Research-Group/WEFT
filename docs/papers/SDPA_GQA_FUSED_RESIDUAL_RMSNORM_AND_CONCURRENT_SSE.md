# Paper #26: SDPA GQA, Fused Residual+RMSNorm, FP32 `tl.dot` Prefill & Concurrent SSE Server

**Volume L — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 reliability, kernel-fusion, and test-coverage improvements across `weft/serve_any.py`, `weft/e8_polytope.py`, `weft/leech_polytope.py`, `csrc/cli/weft_native_engine.h`, and `tests/`:

1. **GQA `F.scaled_dot_product_attention(..., enable_gqa=...)` (`weft/serve_any.py`)**: Replaced `k.repeat_interleave(rep, dim=1)` / `v.repeat_interleave(rep, dim=1)` and manual `matmul` + `softmax` + `matmul` in both `forward()` and `_forward_static_decode()` with `F.scaled_dot_product_attention(..., enable_gqa=(rep > 1))`.
2. **Legacy FP32 `block_scale` Triton `tl.dot` Prefill (`weft/e8_polytope.py`, `weft/leech_polytope.py`)**: Upgraded `_e8_packed_gemm_tiled_kernel` and `_l24_packed_fp_kernel` to `(BLOCK_B=16, BLOCK_M=16)` tiles with `int32` 4-byte loads and `tl.dot(..., input_precision="ieee")`.
3. **Deduplicated `forward()` Embedding & `lm_head` (`weft/serve_any.py`)**: Unified `forward()` to call `self._embed_tokens(input_ids)` and `self._lm_head_logits(h)` directly.
4. **Fused Triton `residual_add + RMSNorm` (`weft/serve_any.py`)**: Added `_try_triton_residual_rms_norm` and `_residual_norm_w`, fusing `residual + attn_out` with the pre-MLP `RMSNorm` into one kernel launch.
5. **Triton WHT Coverage (`weft/incoherence_rotation.py`)**: Confirmed `_try_triton_incoherence` and `_try_triton_invert_incoherence` handle CUDA WHT rotations for `IncoherentE8Linear` / `IncoherentLeech24Linear`.
6. **Concurrent HTTP & SSE Streaming Tests (`tests/test_tokenizer_cpp.py`)**: Added `"stream": True` SSE verification (`data: [DONE]`) and `ThreadPoolExecutor` concurrent `/health` + `/v1/completions` tests against `weft_server`.
7. **Hardened `send_all` in `weft_native_engine.h`**: Added `weft_native::send_all(..., MSG_NOSIGNAL)` handling `EINTR` and partial writes for both JSON replies and SSE chunks.
8. **Full 7-File Regression Verification**: Executed `tests/test_triton_cuda_kernels.py`, `tests/test_e8_ldlq_quality.py`, `tests/test_cpp_e8_model_forward.py`, `tests/test_serve_any_e8_end_to_end.py`, `tests/test_weft_cmd.py`, `tests/test_tokenizer_cpp.py`, and `tests/test_bpe_trie_json.py` together on the final `HEAD`.
