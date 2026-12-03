# Persistent C++ Row-Pool, `leech24_ldlq`, Sensitivity-Allocated `1.5B` Benchmarks, and Load Profiling

## Abstract
We replace per-layer `std::thread` creation in WEFT's C++ `E8Linear::gemv` with a persistent worker pool (`RowPool`) that decodes `u4`/`u8` superblock scales per-row in parallel, trim redundant `.contiguous()`/reshape calls in Triton kernels, introduce `quantize_linear_leech24_ldlq` (`72x72` Cholesky error-feedback for $\Lambda_{24}$), fix `u4_scales` multi-shell loading (`_load_extra_shell_scales`), and report load-time profiling plus `sensitivity_allocate=True` `DeepSeek-R1-Distill-Qwen-1.5B` results.

## 1. Persistent C++ `RowPool` & Inline Row Scale Decode
Previously, `E8Linear::gemv` spawned and joined 8 `std::thread`s per layer (`~1,568` thread creations per token) and decoded `bs_dec` single-threaded before dispatching rows. `global_row_pool()` in `csrc/cli/weft_container.h` keeps worker threads alive across all layers, and each worker decodes its `[r0, r1)` slice of `bs_u8`/`bs_u4` inline.
- **C++ CPU decode on `DeepSeek-R1-1.5B`:** `0.80 tok/s` (`1248.26 ms/tok` at `4.76 BPW`) $\to$ **`1.21 tok/s`** (`823.09 ms/tok` at `5.01 BPW`, **`+51%`** throughput even with extra sensitivity shells).

## 2. `leech24_ldlq` (`72x72` Block Cholesky Error-Feedback)
`quantize_linear_leech24_ldlq` in `weft/leech_polytope.py` applies SmoothQuant + Walsh-Hadamard incoherence rotation followed by batched `72x72` Cholesky LDLQ error-feedback across consecutive 24-dim Leech-24 blocks, with optional multi-shell residual refitting.

## 3. `DeepSeek-R1-1.5B` Sensitivity Allocation & Load Profiling
With `e8_ldlq` (`num_shells=1`, `sensitivity_allocate=True`, `pack_int4=True`, `u4_scales=True`):
- **GPU calibration (`282` tokens):** **`8.12s`**.
- **Load breakdown (`1109.00 MB`, `5.01 BPW`):** `container = 19.41s`, `cpu_build = 23.28s` (includes `container`), `h2d = 0.90s` (confirming H2D transfer is `<1s` and container decompression/parsing dominates).
- **Quality & CUDA speed:** `avg cos_sim = 0.8951`, `top1_match = 2/3` (up from `0.8846` / `1/3`), `0.93 tok/s` CUDA decode.
