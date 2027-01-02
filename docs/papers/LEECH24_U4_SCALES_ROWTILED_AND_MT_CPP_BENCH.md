# Leech-24 `u4` Scales, Row-Tiled Polytope GEMV, Zero-Sync GPU Calibration, and Multi-Threaded C++ Runtime

## Abstract
We complete uniform 4-bit nibble block-scale (`u4_scales`) support and row-tiled `batch == 1` Triton GEMV kernels across all WEFT polytope families (`E8Codebook1BPWLinear`, `E8PolytopeLinear`, and `Leech24PolytopeLinear`), eliminate per-hook GPU$\to$CPU synchronization during calibration (`capture_model_calib_inputs`), remove read-only NumPy buffer warnings in `WeftModelContainer.load`, and benchmark `e8_ldlq` (`pack_int4=True, u4_scales=True`) end-to-end on `DeepSeek-R1-Distill-Qwen-1.5B` in both Python CUDA and multi-threaded C++.

## 1. Zero-Sync GPU Calibration & Writable `.weft` Buffers
- **`weft/calibration.py` (`capture_model_calib_inputs`):** Retained detached activations on the model's device during forward hooks and performed a single `.cpu().float()` transfer per layer at the end, reducing 282-token / 196-layer `DeepSeek-R1-1.5B` calibration capture from `386.46s` (CPU) and `107.06s` (per-hook sync) down to **`10.34s`** (`37.4x` speedup vs. CPU).
- **`weft/format.py` (`WeftModelContainer.load`):** Wrapped `zlib.decompress` output in writable `bytearray` objects and replaced `torch.zeros` + `.copy_()` with direct `register_buffer` assignment, eliminating PyTorch non-writable buffer warnings and cutting 1.5B CUDA load time from `66.99s` to `22.09s–29.72s`.

## 2. Uniform `u4_scales` & Row-Tiled `batch == 1` Triton GEMV
- Added `_e8_packed_u8_gemv_rowtiled_kernel` (`BLOCK_M=32, BLOCK_BLK=8, IS_U4`) to `weft/e8_polytope.py` (`8960 x 1536` single-layer latency `1.955 ms` $\to$ `1.650 ms`, `FWHT = 0.511 ms`).
- Added `_l24_packed_u8_gemv_rowtiled_kernel` (`BLOCK_M=16, BLOCK_BLK=4, IS_U4`) and `u4_scales` support to `weft/leech_polytope.py`, `weft/format.py`, `weft/converter.py`, and `csrc/cli/weft_container.h` (`load_bs24`).

## 3. `DeepSeek-R1-Distill-Qwen-1.5B` `e8_ldlq` (`u4_scales=True`) Benchmark
On `DeepSeek-R1-Distill-Qwen-1.5B` (`num_shells=1`, `pack_int4=True`, `u4_scales=True`, `quantize_embeddings_int4=True`, `compress_entropy=True`, `use_smoothquant=True`):
- **`.weft` size & bit-rate:** `1082.14 MB`, **`4.76 BPW`** (down from `1153.74 MB` / `6.01 BPW` with `u8_scales`).
- **Quality vs. FP16:** `avg cos_sim = 0.8846`, `top1_match = 1/3`, coherent generation (`'The capital of France is represented as a string in the form "abc", where a is the first character'`).
- **Throughput:** Python CUDA `0.80 tok/s` (`29.72s` load); multi-threaded C++ (`weft_model_loader.h`, AVX-512) `0.80 tok/s` (`1248.26 ms/tok`, `34.46s` load).
