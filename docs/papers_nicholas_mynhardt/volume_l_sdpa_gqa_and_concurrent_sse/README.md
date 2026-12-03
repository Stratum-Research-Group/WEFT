# Volume L: SDPA GQA, Fused Residual+RMSNorm, FP32 `tl.dot` Prefill & Concurrent SSE Server

**Paper #26:** [SDPA_GQA_FUSED_RESIDUAL_RMSNORM_AND_CONCURRENT_SSE.md](../../papers/SDPA_GQA_FUSED_RESIDUAL_RMSNORM_AND_CONCURRENT_SSE.md)

## Scope
- `F.scaled_dot_product_attention(..., enable_gqa=(rep > 1))`, deduplicated `_embed_tokens` / `_lm_head_logits`, and fused `_try_triton_residual_rms_norm` in `weft/serve_any.py`.
- `(BLOCK_B=16, BLOCK_M=16)` `int32` + `tl.dot(..., input_precision="ieee")` in `_e8_packed_gemm_tiled_kernel` and `_l24_packed_fp_kernel`.
- `weft_native::send_all(..., MSG_NOSIGNAL)` in `csrc/cli/weft_native_engine.h`.
- Concurrent `ThreadPoolExecutor` + SSE `"stream": true` tests in `tests/test_tokenizer_cpp.py` and FP32/residual-RMSNorm tests in `tests/test_triton_cuda_kernels.py`.
