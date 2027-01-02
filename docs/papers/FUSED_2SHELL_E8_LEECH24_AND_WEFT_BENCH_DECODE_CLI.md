# Paper #30: Fused 2-Shell E8/Leech24 Triton GEMV, `weft bench-decode` & Occupancy Benchmarks

**Volume LIV — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 kernel-fusion, CLI, and regression-testing updates across `weft/e8_polytope.py`, `weft/leech_polytope.py`, `weft/cli.py`, and `tests/test_triton_cuda_kernels.py`:

1. **Fused 2-Shell `E8PolytopeLinear` `B == 1` Triton GEMV (`weft/e8_polytope.py`)**: Added `_try_triton_e8_packed_2shell_gemv` (`_e8_packed_u8_2shell_gemv_kernel`), loading `x * scale_g` once and accumulating both shells in registers before a single store.
2. **Fused 2-Shell `Leech24PolytopeLinear` `B == 1` Triton GEMV (`weft/leech_polytope.py`)**: Added `_try_triton_leech24_packed_2shell_gemv` (`_l24_packed_u8_2shell_gemv_kernel`), accumulating both Leech24 shells in registers.
3. **Register/Occupancy Tile Empirical Tuning (`weft/e8_polytope.py`, `weft/leech_polytope.py`)**: Benchmarked `(BLOCK_M=16, BLOCK_BLK=4)` (`199.44 tok/s` E8) vs `(BLOCK_M=32, BLOCK_BLK=8)` (`301.53 tok/s` E8) and `(BLOCK_M=16, BLOCK_BLK=2)` (`320.78 tok/s` Leech24) vs `(BLOCK_M=16, BLOCK_BLK=4)` (`345.52 tok/s` Leech24), retaining the faster `(32, 8)` and `(16, 4)` tilings.
4. **Removed Redundant Import in `IncoherentE8_1BPWLinear.forward` (`weft/e8_polytope.py`)**: Uses module-level `apply_incoherence_transform`.
5. **Avoided Redundant `.to(x.dtype)` Casts (`weft/e8_polytope.py`, `weft/leech_polytope.py`)**: Returns `y` directly when `x.dtype == torch.float32`.
6. **`weft bench-decode` CLI Subcommand (`weft/cli.py`)**: Dispatches `uv run weft bench-decode ...` cleanly to `scripts/bench_decode.py` with `sys.argv[2:]` preserved verbatim.
7. **2-Shell, `e8_1bpw_ldlq` CUDAGraph & CLI Tests (`tests/test_triton_cuda_kernels.py`)**: Added `test_e8_and_leech24_2shell_b1_triton_parity` (`u4` & `u8`), `test_e8_1bpw_ldlq_cudagraph_parity`, and `test_weft_bench_decode_cli_help`.
