# Volume XLIV, Chapter 1: Persistent C++ `RowPool` and `leech24_ldlq`

## 1. Persistent `RowPool` in `csrc/cli/weft_container.h`
`RowPool` maintains `min(8, hardware_concurrency)` persistent worker threads synchronized via a mutex, condition variables, and a generation counter. Each worker decodes its own `[r0, r1)` block-scale slice (`row_bs`) before calling `weft::e8_polytope_linear_forward`. On `DeepSeek-R1-1.5B`, C++ CPU decode improved from `0.80 tok/s` (`1248.26 ms/tok`) to **`1.21 tok/s`** (`823.09 ms/tok`).

## 2. `quantize_linear_leech24_ldlq` (`72x72` Superblock Cholesky)
`weft/leech_polytope.py` implements `quantize_linear_leech24_ldlq`, propagating each 24-dim Golay/Leech quantization residual across `72`-dim superblocks via `H^{-1}` and refitting extra shells against `w_rot_orig`.
