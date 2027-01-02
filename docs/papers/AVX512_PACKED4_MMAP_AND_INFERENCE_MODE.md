# Inline AVX-512 Packed-4 Polytope GEMV, Zero-Copy `mmap` Loading, and Fast Inference Runtime

## Abstract
We implement inline 4-bit nibble unpacking in AVX-512 (`e8_polytope_packed4_forward`), eliminating the $2\times$ `packed_int4` $\to$ `int8` memory expansion on C++ load; add `verify_checksum=False` `mmap` loading in `WeftModelContainer.load` (`29%` faster container load); eliminate redundant `.to().contiguous()` checks in Triton FWHT and wrap `UniversalSubBitModel.generate` in `torch.inference_mode()`; and add a `512x512` multi-threaded `RowPool` C++ parity test (`test_cpp_rowpool_multithreaded_512_exact`).

## 1. AVX-512 Inline `packed_int4` Nibble GEMV (`e8_polytope_packed4_forward`)
Previously, `csrc/cli/weft_container.h` expanded `packed_int4` nibbles into `std::vector<int8_t> q_int8` (`2x` RAM) on load. `e8_polytope_packed4_forward` in `csrc/avx512/e8_polytope_avx512.h` reads `q_packed4` directly using AVX-512F (`_mm512_cvtepu8_epi32`, `_mm512_slli_epi32(..., 28)`, `_mm512_srai_epi32(..., 28)`, `_mm512_mask_blend_ps`), halving C++ weight memory bandwidth and RAM for `packed_int4` E8 models.

## 2. `mmap` Container Loading & Inference-Mode Runtime
- **`weft/format.py` & `weft/serve_any.py`:** `WeftModelContainer.load(..., verify_checksum=False)` maps the `.weft` payload via `mmap.mmap(..., ACCESS_READ)` and releases the `memoryview` cleanly in `finally:`.
- **`weft/incoherence_rotation.py` & `weft/serve_any.py`:** `_try_triton_incoherence` skips redundant `.to().contiguous()` calls when `signs_in` / `smooth_scales` are already resident and contiguous; `generate` / `generate_step` run under `@torch.inference_mode()`.

## 3. Local `4L-1024` Benchmark (`e8_ldlq`, `pack_int4=True`, `u4_scales=True`)
- **Container load:** `0.021s` (`verify_checksum=True`) $\to$ **`0.015s`** (`verify_checksum=False`, `mmap`).
- **CUDA KV-cached `generate`:** **`68.21 tok/s`**.
- **Native C++ (`e8_polytope_packed4_forward` + `RowPool`, AVX-512):** `0.084s` load, **`530.63 tok/s`** decode.
- *(Note: External HuggingFace `gpt2` / `DeepSeek-R1-1.5B` runs were skipped as the local HF cache had been cleared.)*
