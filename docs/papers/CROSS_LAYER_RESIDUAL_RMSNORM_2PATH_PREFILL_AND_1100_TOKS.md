# Paper #29: Cross-Layer Residual+RMSNorm Fusion, 2-Path Prefill `u_gemm` & >1,100 tok/s CUDA Decode

**Volume LIII — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 optimizations across `weft/serve_any.py`, `csrc/avx512/e8_polytope_avx512.h`, `weft/format.py`, `weft/converter.py`, `weft/leech_polytope.py`, `scripts/bench_decode.py`, and `tests/test_tokenizer_cpp.py`:

1. **Cross-Layer `mlp_residual + mlp_out` + `RMSNorm` Fusion (`weft/serve_any.py`)**: Extended `_residual_norm_w` across layer boundaries in `forward()` and `_forward_static_decode()`, fusing `mlp_residual + mlp_out` with the next layer's `input_layernorm` (and final `model.norm.weight`).
2. **Deduplicated `e8_polytope_packed4_forward` (`csrc/avx512/e8_polytope_avx512.h`)**: Delegated `e8_polytope_packed4_forward` to `e8_polytope_packed4_scaled_forward_impl<0>`, inheriting the 2-row AVX-512 ZMM unroll and OpenMP scaling while removing ~70 lines of duplicate code.
3. **Fused 2-Path `B > 1` Prefill `u_gemm` (`weft/format.py`)**: Added `_subbit_u_gemm_2path_kernel` for `B > 1, num_paths == 2`, eliminating the extra `ACCUMULATE` HBM read-modify-write during prefill.
4. **Throttled `empty_cache()` in Converter (`weft/converter.py`)**: Added `_maybe_empty_cache()` flushing CUDA cache every 8 invocations instead of after every layer.
5. **Prefill + `e8_1bpw_ldlq` Benchmark (`scripts/bench_decode.py`)**: Added `prefill_tok_per_s` (`prompt_len=64`) and `e8_1bpw_ldlq` mode.
6. **Module-Level WHT Import (`weft/leech_polytope.py`)**: Moved `apply_incoherence_transform` import out of `IncoherentLeech24Linear.forward`.
7. **HTTP `/v1/models` Keep-Alive & `SIGTERM` Tests (`tests/test_tokenizer_cpp.py`)**: Verified `Keep-Alive` across `/health` & `/v1/models` and clean `SIGTERM` (`rc == 0`) shutdown.

---

## Standalone Benchmarks (`scripts/bench_decode.py --tokens 32 --prompt-len 64`, `4L-1024` CUDA)

| Mode | Decode (`tok/s`) | Latency (`ms/tok`) | Prefill (`tok/s`, `len=64`) |
| :--- | ---: | ---: | ---: |
| `subbit` (`WeftSubBitLinear` + `CUDAGraph`) | **`1126.10`** | **`0.89`** | **`14,296.18`** |
| `e8_1bpw_ldlq` (`packed_runtime=True` + `CUDAGraph`) | **`930.67`** | **`1.07`** | **`9,645.27`** |
| `leech24_ldlq` (`packed_runtime=True` + `CUDAGraph`) | **`345.52`** | **`2.89`** | **`7,806.38`** |
| `e8_ldlq` (`packed_runtime=True` + `CUDAGraph`) | **`301.53`** | **`3.32`** | **`8,142.05`** |
