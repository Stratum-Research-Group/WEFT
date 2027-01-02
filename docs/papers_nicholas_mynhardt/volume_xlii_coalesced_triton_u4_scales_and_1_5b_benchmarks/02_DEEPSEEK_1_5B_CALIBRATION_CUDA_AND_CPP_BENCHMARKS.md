# Volume XLII, Chapter 2: `DeepSeek-R1-Distill-Qwen-1.5B` Calibration, CUDA, and C++ Benchmarks

## 1. Calibration Rank-Deficiency Effect in `64x64` LDLQ
With only ~15 calibration tokens, the `64x64` block Hessian $H = X^T X / n$ is rank-deficient, yielding `avg cos_sim = 0.3832` (`0/3` top-1) on `DeepSeek-R1-Distill-Qwen-1.5B` (`e8_1bpw_ldlq`, `num_shells=2`). Increasing calibration to `282` multi-paragraph tokens raises `avg cos_sim` to `0.7705` (`0.8774`, `0.7860` with `1/3` top-1, `0.6482`) even with 4-bit `u4_scales=True`.

## 2. Python CUDA vs. Native C++ Runtime Comparison
Measured on `DeepSeek-R1-Distill-Qwen-1.5B` (`1067.16 MB` `.weft`, `e8_1bpw_ldlq`, 2 shells, `u4_scales=True`):
- **Python `UniversalSubBitModel` (CUDA, `packed_runtime=True`, parallel `zlib`):** `66.99s` load, `0.71 tok/s` (`1414.99 ms/tok`).
- **Native C++ (`weft_model_loader.h`, AVX-512 CPU):** `27.12s` load (`2.47x` faster), `0.81 tok/s` (`1241.10 ms/tok`), confirming that Python per-layer dispatch and tensor-allocation overhead dominates small-batch Python CUDA execution.
