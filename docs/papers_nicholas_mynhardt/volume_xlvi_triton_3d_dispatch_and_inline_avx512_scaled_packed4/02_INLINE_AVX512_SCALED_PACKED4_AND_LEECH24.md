# Volume XLVI, Chapter 2: Inline AVX-512 Scaled Packed-4 GEMV and Leech-24 `q_packed4`

## 1. Zero-Scratch `e8_polytope_packed4_scaled_forward`
`csrc/avx512/e8_polytope_avx512.h` introduces `e8_polytope_packed4_scaled_forward`, supporting `scale_mode` `0` (`fp32`), `1` (`E8 u8`), `2` (`E8 u4`), `3` (`Leech-24 u8`), and `4` (`Leech-24 u4`) inline inside the AVX-512F ZMM loop. `csrc/cli/weft_container.h` now keeps `q_packed4` packed for both E8 and Leech-24 (`load_q24`), raising `4L-1024` C++ `RowPool` decode from `530.63 tok/s` to **`632.99 tok/s`**.
