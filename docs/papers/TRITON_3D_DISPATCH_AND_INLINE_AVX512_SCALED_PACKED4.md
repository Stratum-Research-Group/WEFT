# Unlocking 3D Triton Transformer Dispatch (`3.88×` CUDA Speedup) and Inline AVX-512 Scaled Packed-4 GEMV

## Abstract
Profiling `UniversalSubBitModel.generate` on CUDA revealed that `E8PolytopeLinear`, `E8Codebook1BPWLinear`, and `Leech24PolytopeLinear` gated their Triton kernels on `x.ndim == 2`, causing all 3D `(batch, seq_len, hidden)` transformer activations to fall back to `reconstruct_weight()` + `F.linear`. Supporting `x.ndim >= 2` via 2D flattening accelerated `4L-1024` CUDA KV-cached `generate()` by **`3.88×`** (`68.21 tok/s` $\to$ **`264.32 tok/s`**). Simultaneously, fusing inline `u8`/`u4` superblock scale decoding into AVX-512 (`e8_polytope_packed4_scaled_forward`) and extending `q_packed4` to Leech-24 raised `4L-1024` C++ `RowPool` decode from `530.63 tok/s` to **`632.99 tok/s`**.

## 1. 3D Activation Dispatch Fix (`x.ndim >= 2`)
In `weft/e8_polytope.py` (`E8PolytopeLinear.forward`, `E8Codebook1BPWLinear.forward`) and `weft/leech_polytope.py` (`Leech24PolytopeLinear.forward`), 3D/ND inputs are flattened via `x_2d = x.reshape(-1, x.shape[-1])` before Triton dispatch and reshaped back to `(*x.shape[:-1], out_features)`.
- **Measured `4L-1024` CUDA KV-cached `generate()`:** `68.21 tok/s` $\to$ **`264.32 tok/s`** (`3.88×`).

## 2. Inline AVX-512 Scaled Packed-4 GEMV & Leech-24 `q_packed4`
- **`csrc/avx512/e8_polytope_avx512.h` (`e8_polytope_packed4_scaled_forward`):** Decodes `u8`/`u4` E8 and Leech-24 superblock scales inline inside the AVX-512F ZMM loop, eliminating the per-worker `row_bs` `std::vector<float>` scratch buffer.
- **`csrc/cli/weft_container.h` (`load_q24`):** Stores Leech-24 `packed_int4` weights directly in `q_packed4` without $2\times$ `int8` expansion.
- **Measured `4L-1024` C++ `RowPool` decode:** `530.63 tok/s` $\to$ **`632.99 tok/s`** (`+19.3%`).

## 3. CLI & `mmap` Fix
- Fixed `mmap` slicing in `weft/format.py` (`WeftModelContainer.load(..., verify_checksum=False)`) to slice `mmap.mmap` directly (`base_off = payload_start`) without creating `memoryview` objects that block `mm.close()`.
- Added `--no-verify-checksum` to `weft bench`, `weft chat`, and `weft eval` in `weft/cli.py`.
