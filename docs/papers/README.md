# WEFT Technical Papers Index

1. [QUIP_INCOHERENCE_E8.md](QUIP_INCOHERENCE_E8.md) — Walsh-Hadamard incoherence preconditioning for $E_8$ quantization
2. [GPTQ_LDLQ_POLYTOPE.md](GPTQ_LDLQ_POLYTOPE.md) — Second-order Cholesky LDLQ error-feedback for $E_8$ blocks
3. [LEECH24_GOLAY_QUANTIZATION.md](LEECH24_GOLAY_QUANTIZATION.md) — 24D Construction-B Golay/Leech $\Lambda_{24}$ quantization
4. [SMOOTHQUANT_OUTLIER_SCALING.md](SMOOTHQUANT_OUTLIER_SCALING.md) — Activation-weight SmoothQuant outlier migration
5. [PLATOS_KEY_PROCRUSTES_ALIGNMENT.md](PLATOS_KEY_PROCRUSTES_ALIGNMENT.md) — Closed-form orthogonal Procrustes activation alignment
6. [GROUPED_POLYTOPE_MOE.md](GROUPED_POLYTOPE_MOE.md) — Grouped Voronoi polytope MoE routing
7. [TROPICAL_POLYTOPE_MOE_HOMOTOPY.md](TROPICAL_POLYTOPE_MOE_HOMOTOPY.md) — Tropical homotopy continuation for sparse facet routing
8. [MOLT_LOOPED_POLYTOPE_DEPTH.md](MOLT_LOOPED_POLYTOPE_DEPTH.md) — Looped polytope transformer depth (`MoLTLoopBlock`)
9. [SUBBIT_VS_LATTICE_CONVERGENCE.md](SUBBIT_VS_LATTICE_CONVERGENCE.md) — Sub-bit factorization vs lattice quantization convergence
10. [WSP_ZERO_GRADIENT_REPAIR.md](WSP_ZERO_GRADIENT_REPAIR.md) — Weight-Space Programming zero-gradient & dead-facet repair
11. [FORMAL_LEAN4_MATHLIB_GROUNDING.md](FORMAL_LEAN4_MATHLIB_GROUNDING.md) — 100% Mathlib Lean 4 formal verification suite (`557/557`)
12. [EMEANS_VORONOI_INIT.md](EMEANS_VORONOI_INIT.md) — E-Means spherical Voronoi anchor initialization
13. [E8_240_ROOT_1BPW_CODEBOOK.md](E8_240_ROOT_1BPW_CODEBOOK.md) — 240-root $E_8$ codebook ($1.0\text{ BPW}$) & `uint8` superblock scales
14. [FUSED_TRITON_PACKED_POLYTOPE_KERNELS.md](FUSED_TRITON_PACKED_POLYTOPE_KERNELS.md) — Tiled Triton packed-int4/codebook GEMM & FWHT kernels
15. [PACKED_RUNTIME_AND_NATIVE_CPP_INFERENCE.md](PACKED_RUNTIME_AND_NATIVE_CPP_INFERENCE.md) — `packed_runtime=True`, `zlib` containers, & C++ parity
16. [SENSITIVITY_SHELL_ALLOCATION_AND_EMBEDDING_QUANT.md](SENSITIVITY_SHELL_ALLOCATION_AND_EMBEDDING_QUANT.md) — Sub-FP16 sensitivity shells, CUDA chunking, & `int4` embeddings
17. [PACKED_SUPERBLOCK_RUNTIME_AND_EMPIRICAL_POLYTOPE_EVAL.md](PACKED_SUPERBLOCK_RUNTIME_AND_EMPIRICAL_POLYTOPE_EVAL.md) — Packed Leech-24 C++ scales, SmoothQuant-fused FWHT, & `gpt2` evaluation
18. [COALESCED_E8_TRITON_U4_SCALES_AND_1_5B_BENCHMARK.md](COALESCED_E8_TRITON_U4_SCALES_AND_1_5B_BENCHMARK.md) — Coalesced row-tiled E8 GEMV, `bs_u4` scales, & `DeepSeek-R1-1.5B` benchmarks
19. [LEECH24_U4_SCALES_ROWTILED_AND_MT_CPP_BENCH.md](LEECH24_U4_SCALES_ROWTILED_AND_MT_CPP_BENCH.md) — Leech-24 `u4_scales`, row-tiled GEMV, zero-sync GPU calib (`10.3s`), & 1.5B `e8_ldlq` (`4.76 BPW`)
20. [PERSISTENT_CPP_ROWPOOL_LEECH24_LDLQ_AND_SENSITIVITY_1_5B.md](PERSISTENT_CPP_ROWPOOL_LEECH24_LDLQ_AND_SENSITIVITY_1_5B.md) — Persistent C++ `RowPool` (`1.21 tok/s`), `leech24_ldlq`, & `1.5B` sensitivity/load profile
21. [AVX512_PACKED4_MMAP_AND_INFERENCE_MODE.md](AVX512_PACKED4_MMAP_AND_INFERENCE_MODE.md) — Inline AVX-512 `packed_int4` GEMV (`530.63 tok/s` 4L-1024), `mmap` load, & `@torch.inference_mode()`
22. [TRITON_3D_DISPATCH_AND_INLINE_AVX512_SCALED_PACKED4.md](TRITON_3D_DISPATCH_AND_INLINE_AVX512_SCALED_PACKED4.md) — 3D Triton dispatch (`3.88×` CUDA `264.3 tok/s`), inline AVX-512 scaled packed-4 (`633.0 tok/s`), & `--no-verify-checksum`
23. [ROW_TILED_PREFILL_TEMPLATIZED_AVX512_AND_DENSE_CUDA_CACHE.md](ROW_TILED_PREFILL_TEMPLATIZED_AVX512_AND_DENSE_CUDA_CACHE.md) — Row-tiled `batch > 1` Triton prefill, templatized AVX-512 scaled packed-4, `UniversalSubBitModel.to()` dense CUDA caching (`4L-1024` `26.26 -> 114.47 tok/s`), & proxy-isolated server test
24. [CUDAGRAPH_STATIC_KV_TRITON_SUBBIT_AND_OMP_AVX512.md](CUDAGRAPH_STATIC_KV_TRITON_SUBBIT_AND_OMP_AVX512.md) — Static KV-cache, precomputed RoPE, `CUDAGraph` decode, fused Triton `WeftSubBitLinear` (`780.56 tok/s`), `uint32`+`tl.dot` prefill, OpenMP AVX-512, & `weft_server.cpp` hardening
25. [CONCURRENT_SERVER_FUSED_TRITON_NORMS_AND_LATTICE_CUDAGRAPH.md](CONCURRENT_SERVER_FUSED_TRITON_NORMS_AND_LATTICE_CUDAGRAPH.md) — `weft_send_all` + `worker_pool` HTTP dispatch, fused Triton `RMSNorm`/`SwiGLU`/`i4_embed`, 2-block `tl.dot` 1-BPW prefill, `e8_ldlq`/`leech24_ldlq` CUDAGraph parity, & `test_triton_cuda_kernels.py`
26. [SDPA_GQA_FUSED_RESIDUAL_RMSNORM_AND_CONCURRENT_SSE.md](SDPA_GQA_FUSED_RESIDUAL_RMSNORM_AND_CONCURRENT_SSE.md) — `F.scaled_dot_product_attention` GQA, fused Triton `residual+RMSNorm`, FP32 `tl.dot` prefill, `weft_native::send_all`, & concurrent SSE server tests
27. [CACHED_CUDAGRAPH_FP16_HEAD_2ROW_AVX512_AND_KEEPALIVE.md](CACHED_CUDAGRAPH_FP16_HEAD_2ROW_AVX512_AND_KEEPALIVE.md) — Cached `CUDAGraph` reuse, FP16 `lm_head` (`subbit` `913.3 tok/s`, `e8_ldlq` `326.3`, `leech24_ldlq` `363.9`), 2-row AVX-512, HTTP `Keep-Alive`, & `bench_decode.py`
28. [PREFILL_LAST_ONLY_INT32_DECODE_FUSED_2PATH_AND_SIGNAL_SERVER.md](PREFILL_LAST_ONLY_INT32_DECODE_FUSED_2PATH_AND_SIGNAL_SERVER.md) — `last_only` prefill slicing, `int32` `B == 1` E8/Leech24 GEMV (`e8_ldlq` `347.3 tok/s`), fused 2-path `WeftSubBitLinear`, 2-row `e8_polytope_forward`, & `weft_server` signal shutdown
29. [CROSS_LAYER_RESIDUAL_RMSNORM_2PATH_PREFILL_AND_1100_TOKS.md](CROSS_LAYER_RESIDUAL_RMSNORM_2PATH_PREFILL_AND_1100_TOKS.md) — Cross-layer `residual+RMSNorm` (`subbit` `1126.1 tok/s`, `e8_1bpw_ldlq` `930.7 tok/s`), 2-path `B > 1` `u_gemm`, deduplicated `packed4` AVX-512, throttled `empty_cache`, & `SIGTERM` test
30. [FUSED_2SHELL_E8_LEECH24_AND_WEFT_BENCH_DECODE_CLI.md](FUSED_2SHELL_E8_LEECH24_AND_WEFT_BENCH_DECODE_CLI.md) — Fused 2-shell E8/Leech24 `B == 1` Triton GEMV, `weft bench-decode` CLI, occupancy tuning, & 2-shell/`e8_1bpw_ldlq` tests
31. [END_TO_END_WEFT_ROUNDTRIP_VERIFICATION_GATE.md](END_TO_END_WEFT_ROUNDTRIP_VERIFICATION_GATE.md) — End-to-end `.weft` pre- vs post-conversion roundtrip gate (`--weft-roundtrip`) & `/run/media/akarta/AI` HF cache migration
