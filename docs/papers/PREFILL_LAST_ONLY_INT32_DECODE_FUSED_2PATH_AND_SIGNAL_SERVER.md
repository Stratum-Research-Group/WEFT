# Paper #28: Prefill `last_only` Slicing, `int32` Decode GEMV, Fused 2-Path SubBit & Signal-Safe Server

**Volume LII — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 performance, kernel-fusion, and server-reliability upgrades across `weft/serve_any.py`, `weft/e8_polytope.py`, `weft/leech_polytope.py`, `weft/format.py`, `csrc/avx512/e8_polytope_avx512.h`, `csrc/cli/weft_server.cpp`, and `tests/test_triton_cuda_kernels.py`:

1. **Prefill `last_only` `lm_head` Slicing (`weft/serve_any.py`)**: `UniversalSubBitModel.forward(..., last_only=True)` slices `h[:, -1:, :]` before `model.norm` and `_lm_head_logits` during `generate()` prefill, avoiding full-prompt `[B, seq_len, vocab_size]` logits materialization.
2. **`int32` 4-Byte Vectorized Loads in `B == 1` Triton Decode (`weft/e8_polytope.py`, `weft/leech_polytope.py`)**: Upgraded `_e8_packed_u8_gemv_rowtiled_kernel` and `_l24_packed_u8_gemv_rowtiled_kernel` to `pc.view(torch.int32)` 4-byte loads, lifting `e8_ldlq` `4L-1024` CUDA decode to **`347.31 tok/s`** (`2.88 ms/tok`).
3. **Fused 2-Path `WeftSubBitLinear` `B == 1` GEMV (`weft/format.py`)**: Added `_subbit_v_gemv_2path_kernel` (`grid=(2, W, SPLIT_K)`) and `_subbit_u_gemv_2path_kernel`, accumulating both paths in registers before a single `out` store.
4. **Triton WHT Audit (`weft/incoherence_rotation.py`)**: Verified `_try_triton_incoherence` executes `B == 1` Hadamard rotations in a single launch with zero host syncs.
5. **2-Row Unrolled AVX-512 `e8_polytope_forward` (`csrc/avx512/e8_polytope_avx512.h`)**: Unrolled `e8_polytope_forward` across `(o, o+1)` to reuse `x_scaled` ZMM loads across adjacent output rows.
6. **Graceful `SIGINT`/`SIGTERM` Shutdown (`csrc/cli/weft_server.cpp`)**: Added `weft_signal_handler` + `poll(250ms)` loop before `accept()` so `weft_server` unmaps weights and closes `server_fd` cleanly on termination signals.
7. **Regression Tests (`tests/test_triton_cuda_kernels.py`)**: Added `last_only=True` vs `last_only=False` prefill logits parity checks alongside `B == 1` `int32` E8/Leech24 and fused 2-path `WeftSubBitLinear` verification.
