# Volume LIII: Cross-Layer Residual+RMSNorm Fusion, 2-Path Prefill `u_gemm` & >1,100 tok/s CUDA Decode

**Paper #29:** [CROSS_LAYER_RESIDUAL_RMSNORM_2PATH_PREFILL_AND_1100_TOKS.md](../../papers/CROSS_LAYER_RESIDUAL_RMSNORM_2PATH_PREFILL_AND_1100_TOKS.md)

## Scope
- Cross-layer `mlp_residual + mlp_out` + `RMSNorm` fusion in `weft/serve_any.py` (`subbit` **`1126.10 tok/s`**, `0.89 ms/tok`; `e8_1bpw_ldlq` **`930.67 tok/s`**).
- Deduplicated `e8_polytope_packed4_forward` -> `e8_polytope_packed4_scaled_forward_impl<0>` (`csrc/avx512/e8_polytope_avx512.h`).
- Fused 2-path `B > 1` `_subbit_u_gemm_2path_kernel` (`weft/format.py`).
- Throttled `_maybe_empty_cache()` in `weft/converter.py` and module-level WHT import in `weft/leech_polytope.py`.
- `prefill_tok_per_s` in `scripts/bench_decode.py` + `Keep-Alive` / `SIGTERM` checks in `tests/test_tokenizer_cpp.py`.
