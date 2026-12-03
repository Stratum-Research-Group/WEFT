# Paper #27: Cached CUDA Graph Reuse, FP16 `lm_head`, 2-Row AVX-512 & HTTP Keep-Alive

**Volume LI — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-03

---

## Abstract

This paper documents 8 performance, memory-efficiency, and tooling upgrades across `weft/serve_any.py`, `csrc/avx512/e8_polytope_avx512.h`, `weft/leech_polytope.py`, `weft/format.py`, `csrc/cli/weft_server.cpp`, `scripts/bench_decode.py`, and `tests/`:

1. **Cached `CUDAGraph` & Power-of-2 Static KV-Bucket Reuse (`weft/serve_any.py`)**: `UniversalSubBitModel.generate()` now caches captured `(batch_size, cap, device, dtype)` CUDA Graphs in `self._cuda_graph_cache`, reusing pre-allocated KV buffers and `attn_mask` across consecutive calls without re-capturing.
2. **FP16 `lm_head` Bandwidth Cut (`weft/serve_any.py`)**: `_lm_head_logits` caches `dense_head.t()` (or tied `embed_tokens.t()`) in `torch.float16` on CUDA, halving `lm_head` GEMV memory traffic.
3. **2-Row Unrolled AVX-512 ZMM Loop (`csrc/avx512/e8_polytope_avx512.h`)**: `e8_polytope_packed4_scaled_forward_impl<SCALE_MODE>` processes 2 output rows (`o, o+1`) per `b` loop, reusing `xv` in ZMM registers and hiding FMA latency.
4. **Chunked FP16 `leech24` Codebook Search (`weft/leech_polytope.py`)**: `nearest_golay_leech24` chunks inputs > `4096` rows and uses `float16` matmul on CUDA to bound peak memory.
5. **Pre-Allocated `B == 1` Scratch Buffer (`weft/format.py`)**: `_try_triton_subbit_forward` caches the `(1, rank)` `z` scratch tensor across `B == 1` decode calls.
6. **HTTP/1.1 `Keep-Alive` (`csrc/cli/weft_server.cpp`)**: Added bounded (`64`-request) `Connection: keep-alive` reuse on `/health`, `/v1/adapters`, and `/v1/models` inside `worker_pool`.
7. **Reproducible Decode Benchmark (`scripts/bench_decode.py`, `scripts/weft_cmd.py` Step `09.5`)**: Added `scripts/bench_decode.py` and synced `docs/WEFT_STEP_BY_STEP_PLAYBOOK.md`.
8. **Reuse & Chunking Regression Tests (`tests/test_triton_cuda_kernels.py`, `tests/test_tokenizer_cpp.py`)**: Added tests for multi-prompt cached `CUDAGraph` reuse, chunked `nearest_golay_leech24`, and HTTP/1.1 `Keep-Alive` connection reuse.

---

## Benchmarks (`scripts/bench_decode.py --tokens 32`, `4L-1024` CUDA)

| Mode | Throughput (`tok/s`) | Latency (`ms/tok`) |
| :--- | ---: | ---: |
| `subbit` (`WeftSubBitLinear` + `CUDAGraph` + FP16 `lm_head`) | **`913.34`** | **`1.09`** |
| `e8_ldlq` (`packed_runtime=True` + `CUDAGraph`) | **`326.30`** | **`3.06`** |
| `leech24_ldlq` (`packed_runtime=True` + `CUDAGraph`) | **`363.92`** | **`2.75`** |
