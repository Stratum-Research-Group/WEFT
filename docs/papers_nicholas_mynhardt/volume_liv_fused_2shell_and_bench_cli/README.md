# Volume LIV: Fused 2-Shell E8/Leech24 Triton GEMV, `weft bench-decode` & Occupancy Benchmarks

**Paper #30:** [FUSED_2SHELL_E8_LEECH24_AND_WEFT_BENCH_DECODE_CLI.md](../../papers/FUSED_2SHELL_E8_LEECH24_AND_WEFT_BENCH_DECODE_CLI.md)

## Scope
- `_try_triton_e8_packed_2shell_gemv` (`weft/e8_polytope.py`) and `_try_triton_leech24_packed_2shell_gemv` (`weft/leech_polytope.py`).
- Empirical `BLOCK_M`/`BLOCK_BLK` tuning retaining `(32, 8)` for E8 and `(16, 4)` for Leech24.
- `weft bench-decode` CLI subcommand in `weft/cli.py`.
- Regression tests in `tests/test_triton_cuda_kernels.py` (`2-shell` E8/Leech24 parity, `e8_1bpw_ldlq` CUDAGraph parity, `weft bench-decode --help`).
