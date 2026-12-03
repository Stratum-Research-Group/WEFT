# Paper #23: Row-Tiled Triton Prefill, Templatized AVX-512 Scaled Packed-4 & Dense CUDA Decode Caching

**Volume XLVII — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents six targeted engineering upgrades across the WEFT C++20/AVX-512 server, Triton GPU prefill kernels, PyTorch CUDA decode engine (`UniversalSubBitModel`), CLI/evaluation tooling, and test harness:

1. **Proxy-Isolated Localhost Test Harness (`tests/test_tokenizer_cpp.py`)**: `test_server_text_and_chat` previously failed with `HTTP 400: Direct IP access is not allowed` because `urllib.request.urlopen` routed `127.0.0.1` test requests through ambient `HTTP_PROXY` environment variables. Routing `post()` through `urllib.request.build_opener(urllib.request.ProxyHandler({}))` resolves the failure cleanly.
2. **Compile-Time Templatized AVX-512 Scaled Packed-4 (`csrc/avx512/e8_polytope_avx512.h`)**: `e8_polytope_packed4_scaled_forward_impl<int SCALE_MODE>` uses `if constexpr (SCALE_MODE == ...)` for `0..4` (`fp32`, `E8 u8`, `E8 u4`, `Leech24 u8`, `Leech24 u4`), eliminating runtime `scale_mode` branches from the inner ZMM `512`-bit loop via a top-level `switch (scale_mode)`.
3. **Row-Tiled `batch > 1` Triton Prefill Kernels (`weft/e8_polytope.py`, `weft/leech_polytope.py`)**: `_e8_1bpw_gemm_tiled_kernel`, `_e8_packed_u8_gemm_tiled_kernel`, and `_l24_packed_u8_kernel` now tile both batch (`BLOCK_B = 16`) and output rows (`BLOCK_M = 16`), sharing loaded activation tiles across `16` output rows and weight tiles across `16` batch tokens.
4. **`UniversalSubBitModel` CUDA Dense Residency & Decode Caching (`weft/serve_any.py`)**: Profiling `4L-1024` CUDA decode revealed `cudaMemcpyAsync` consuming `50.65%` of CPU time and `91.76%` of CUDA time because `self.dense` (embeddings, `lm_head`, RMSNorm weights) remained on CPU after `.to("cuda")`. Overriding `to()`, caching `_layer_specs_cache`, `_dense_head_t_cache`, RoPE `inv_freq`, and skipping the causal mask for `seq_len == 1` improved `4L-1024` CUDA decode from `26.26 tok/s` (`38.08 ms/tok`) to **`114.47 tok/s`** (`8.74 ms/tok`, `4.36x` speedup).
5. **Tooling & Playbook Sync (`weft/eval_fidelity.py`, `scripts/weft_cmd.py`, `docs/WEFT_STEP_BY_STEP_PLAYBOOK.md`)**: Added `verify_checksum: bool = True` and `--no-verify-checksum` to `eval_fidelity.py`, and updated Phase `05.1` in `scripts/weft_cmd.py` to document `--quant-mode e8_ldlq`, `leech24_ldlq`, `--u4-scales`, and `--no-verify-checksum`.

---

## 1. Proxy-Isolated Test Client (`tests/test_tokenizer_cpp.py`)

When `HTTP_PROXY` is set in sandboxed environments without `127.0.0.1` in `NO_PROXY`, `urllib.request.urlopen("http://127.0.0.1:<port>/v1/completions")` sends loopback traffic to the proxy, which rejects direct IP access with `HTTP 400`. Replacing `urllib.request.urlopen` in `test_server_text_and_chat` with `urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60)` bypasses proxy resolution for local C++ server tests.

## 2. Templatized AVX-512 Scaled Packed-4 (`csrc/avx512/e8_polytope_avx512.h`)

`e8_polytope_packed4_scaled_forward` now dispatches over `scale_mode` (`0..4`) into `e8_polytope_packed4_scaled_forward_impl<SCALE_MODE>`, where `get_bs(o, b)` uses `if constexpr` so GCC/Clang emits specialized branch-free inner AVX-512 loops per scale format.

## 3. Row-Tiled `batch > 1` Triton Prefill Kernels

All three `batch > 1` Triton kernels (`_e8_1bpw_gemm_tiled_kernel`, `_e8_packed_u8_gemm_tiled_kernel`, `_l24_packed_u8_kernel`) now use 2D `(BLOCK_B=16, BLOCK_M=16)` tiles with masked stores (`b_mask[:, None] & m_mask[None, :]`). Verified on CUDA against `batch == 1` sequential execution (`batch=19`, both `u4_scales=False` and `u4_scales=True`) with max absolute difference `1.53e-05`.

## 4. `4L-1024` CUDA Decode Profiling & Optimization

| Metric | Before (`4aecfcc`) | After Optimization | Speedup |
| :--- | ---: | ---: | ---: |
| `4L-1024` CUDA decode (32 tokens) | `26.26 tok/s` (`38.08 ms/tok`) | **`114.47 tok/s`** (`8.74 ms/tok`) | **`4.36x`** |

Key changes in `weft/serve_any.py`:
- `UniversalSubBitModel.to(*args, **kwargs)` moves all `self.dense` tensors to the target device/dtype and resets `_layer_specs_cache` / `_dense_head_t_cache`.
- `_get_layer_specs()` pre-resolves per-layer projection modules and norm weights once.
- `_dense_head_t_cache` caches the transposed `lm_head.weight` (or tied `embed_tokens.weight`) on-device.
- `_get_rope_inv_freq()` caches RoPE inverse frequencies by `(dim, theta, device)`.
- `seq_len == 1` autoregressive decode skips `torch.ones(...).tril(...)` and `masked_fill`.

## 5. Verification Summary

- `tests/test_tokenizer_cpp.py -k test_server_text_and_chat`: `1 passed, 9 deselected`.
- `tests/test_cpp_e8_model_forward.py`: `4 passed`.
- Triton `batch=19` vs `batch=1` CUDA parity (`e8_1bpw`, `e8_packed`, `l24_packed`, `u4_scales` in `{False, True}`): all passed (`max_err <= 1.53e-05`).
- Real-model HF cache benchmarks (`gpt2`, `DeepSeek-R1-1.5B`): skipped (`~/.cache/huggingface/hub/` is empty; air-gapped policy prohibits downloading).
