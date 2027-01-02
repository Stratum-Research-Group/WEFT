# Volume LI: Cached CUDA Graph Reuse, FP16 `lm_head`, 2-Row AVX-512 & HTTP Keep-Alive

**Paper #27:** [CACHED_CUDAGRAPH_FP16_HEAD_2ROW_AVX512_AND_KEEPALIVE.md](../../papers/CACHED_CUDAGRAPH_FP16_HEAD_2ROW_AVX512_AND_KEEPALIVE.md)

## Scope
- Cached `CUDAGraph` reuse + FP16 `lm_head` in `weft/serve_any.py` (`subbit` `913.34 tok/s`, `e8_ldlq` `326.30 tok/s`, `leech24_ldlq` `363.92 tok/s`).
- 2-row unrolled AVX-512 ZMM loop in `csrc/avx512/e8_polytope_avx512.h`.
- Chunked FP16 `nearest_golay_leech24` (`weft/leech_polytope.py`) and `B == 1` scratch `z` cache (`weft/format.py`).
- HTTP/1.1 `Keep-Alive` in `csrc/cli/weft_server.cpp` and `scripts/bench_decode.py` (`weft-cmd` Step `09.5`).
