# Coalesced E8 1-BPW Triton Kernels, 4-Bit Nibble Block Scales, and `DeepSeek-R1-1.5B` Benchmarks

## Abstract
We report the design and empirical evaluation of three system-level improvements to WEFT's sub-2-BPW E8 codebook runtime: (1) a row-tiled coalesced Triton GEMV kernel (`_e8_1bpw_gemv_rowtiled_kernel`, `BLOCK_M=32, BLOCK_BLK=8`), (2) 4-bit nibble-packed block scales (`bs_u4`, `--u4-scales`) across Python, Triton, and C++ (`weft_container.h`), and (3) multi-threaded `zlib` decompression in `WeftModelContainer.load` plus KV-cached `UniversalSubBitModel.generate`. We evaluate these changes end-to-end on `DeepSeek-R1-Distill-Qwen-1.5B` on an RTX 5060 Ti and native C++ AVX-512.

## 1. Row-Tiled Coalesced E8 1-BPW Triton GEMV
The prior `_e8_1bpw_gemm_tiled_kernel` assigned a single output row per CTA (`BLOCK_M=1`) and looped over `in_features` with scalar coordinate loads. For `batch == 1` decode, `_e8_1bpw_gemv_rowtiled_kernel` tiles `BLOCK_M=32` output rows and `BLOCK_BLK=8` E8 blocks (`64` columns) per iteration, loading the activation slice `x * scale_g` once per CTA and `super_scale` once per 8-block superblock.
- **Measured single-layer (`8960 x 1536`, 2-shell) CUDA latency:** `3.507 ms/call` $\to$ `2.731 ms/call` (`22.1%` reduction, identical `cos_sim=0.9595`).

## 2. 4-Bit Nibble-Packed Block Scales (`bs_u4`)
Storing one `uint8` block scale per 8-weight block adds `1.0 BPW` per shell (`4.52 BPW` total for 2-shell `e8_1bpw_ldlq`). `quantize_block_scales_u4` packs two 4-bit `[0..15]` scale indices per `uint8` byte (`0.5 BPW` per shell) with `fp16` `super_scale`, decoded in-register in Triton (`IS_U4`) and C++ (`rd_1bpw_shell`).
- **`DeepSeek-R1-Distill-Qwen-1.5B` (2 shells) `.weft` size:** `1216.65 MB` (`4.52 BPW`, `3.54x`) $\to$ `1067.16 MB` (`3.52 BPW`, `4.54x`).

## 3. Empirical `DeepSeek-R1-Distill-Qwen-1.5B` Results
Increasing LDLQ calibration from ~15 tokens (rank-deficient for `64x64` Cholesky) to `282` multi-paragraph tokens raised average logit cosine similarity against FP16 from `0.3832` (`0/3` top-1) to `0.7705` (`1/3` top-1) even with `u4_scales=True`.
- **Native C++ (`weft_model_loader.h`, AVX-512) load & decode:** `27.12s` load, `0.81 tok/s` (`1241.10 ms/tok`), outperforming Python `UniversalSubBitModel` CUDA load (`66.99s`) and decode (`0.71 tok/s`, `1414.99 ms/tok`) due to Python per-layer dispatch and tensor-copy overhead.
