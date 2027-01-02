# Volume LII: Prefill `last_only` Slicing, `int32` Decode GEMV, Fused 2-Path SubBit & Signal-Safe Server

**Paper #28:** [PREFILL_LAST_ONLY_INT32_DECODE_FUSED_2PATH_AND_SIGNAL_SERVER.md](../../papers/PREFILL_LAST_ONLY_INT32_DECODE_FUSED_2PATH_AND_SIGNAL_SERVER.md)

## Scope
- `last_only=True` prefill `lm_head` slicing in `weft/serve_any.py`.
- `pc.view(torch.int32)` 4-byte vectorized loads in `B == 1` `_e8_packed_u8_gemv_rowtiled_kernel` (`weft/e8_polytope.py`) and `_l24_packed_u8_gemv_rowtiled_kernel` (`weft/leech_polytope.py`).
- Fused 2-path `_subbit_v_gemv_2path_kernel` / `_subbit_u_gemv_2path_kernel` in `weft/format.py`.
- 2-row AVX-512 unroll in `e8_polytope_forward` (`csrc/avx512/e8_polytope_avx512.h`).
- Graceful `SIGINT`/`SIGTERM` `poll()` shutdown in `csrc/cli/weft_server.cpp`.
