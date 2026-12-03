# Volume XLV, Chapter 1: AVX-512 Inline `packed_int4` GEMV and `mmap` Loading

## 1. Eliminating $2\times$ `int8` Expansion in C++ (`e8_polytope_packed4_forward`)
In `csrc/avx512/e8_polytope_avx512.h`, `e8_polytope_packed4_forward` processes 16 packed 4-bit weights (8 bytes = 2 E8 blocks) per ZMM register using pure AVX-512F instructions (`_mm_unpacklo_epi8`, `_mm512_srai_epi32`, `_mm512_mask_blend_ps`, `_mm512_fmadd_ps`), avoiding any `-mavx512dq` dependency while halving C++ weight storage (`q_packed4`) and memory bandwidth.

## 2. `mmap` `.weft` Loading (`verify_checksum=False`)
`WeftModelContainer.load` (`weft/format.py`) accepts `verify_checksum: bool = True`. When `False`, it memory-maps the payload via `mmap.mmap` and releases the `memoryview` in `finally:`, reducing `4L-1024` container load time from `0.021s` to `0.015s`.
