# WEFT Architecture Summary & Master Index

## 1. Core Quantization & Polytope Primitives
- **Incoherent $E_8$ Lattice (`weft/e8_polytope.py`)**: `E8PolytopeLinear`, `IncoherentE8Linear` (Walsh-Hadamard pre-rotation + Rademacher signs + SmoothQuant `smooth_scales`), `quantize_linear_e8_ldlq` (batched 64×64 Cholesky LDLQ error-feedback).
- **24D Leech Lattice ($\Lambda_{24}$, `weft/leech_polytope.py`)**: `Leech24PolytopeLinear` + `nearest_golay_leech24` + 4-bit nibble packing (`pack_int4=True`).
- **Calibration & Alignment (`weft/calibration.py`)**: `capture_model_calib_inputs`, `refit_row_scales_closed_form` (`FIX 15c`), `refit_polytope_scales_adamw`, `compute_smoothquant_scales`, `procrustes_align_activations` (*Plato's Key*).
- **Container & Converter (`weft/format.py`, `weft/converter.py`)**: `WeftModelContainer` (`subbit`, `e8_polytope`, `e8_incoherent`, `leech24_polytope`), `convert_model_to_weft`, `convert_hf_model_to_weft` (auto `Conv1D` transpose).

## 2. Polytope-Native Architectures (`weft/polytope_moe.py`)
- `TropicalPolytopeMoE` + `SphericalVoronoiRouter` + `e_means_init_anchors` (`arXiv:2611.09501`).
- `GroupedTropicalPolytopeMoE` (`arXiv:2611.36205`).
- `MoLTLoopBlock` (`arXiv:2611.34923`).

## 3. Weight-Space Programming (`weft/wsp_audit.py`)
- Zero-gradient scale-fault detection (`audit_weft_container`), median repair (`repair_weft_container`), and dead-facet detection (`audit_polytope_moe_dead_facets`).

## 4. AVX-512 C++ Kernels (`csrc/avx512/`)
- `incoherent_e8_avx512.h`:
  - `IncoherentE8Linear`: **`0.358 ms/iter`** (`768×768` batch-1 CPU GEMV)
  - `IncoherentE8Linear+SmoothQuant`: **`0.221 ms/iter`** (`768×768`)
  - `IncoherentE8Linear-2Shell`: **`0.471 ms/iter`** (`768×768`)
- `leech24_polytope_avx512.h`:
  - `Leech24PolytopeLinear`: **`0.120 ms/iter`** (`768×768` batch-1 CPU GEMV)

## 5. Formal Verification (Lean 4 + Mathlib)
- `bash scripts/verify_lean_public.sh`: **557 / 557 `Genuine_Mathlib`**, `0` `Pure_Core_Verified`, `0` `Generic_Template_Placeholders`, `0` `sorry`, `0` custom `axiom`, `0` compiler warnings.

## 6. Measured Prompt Quality (`gpt2`, `docs/HF_SUBBIT_LDLQ_SQ_REPORT.md`)
- `subbit` (uncalibrated): `0.0%` top-1 match (`cos_sim=0.9984`).
- `e8_incoherent` (`num_shells=2`, `hessian_diag`): `60.0%` top-1 match (`cos_sim=0.9999`).
- `e8_ldlq` (`num_shells=2`, batched Cholesky LDLQ): `80.0%` top-1 match (`cos_sim=1.0000`).
- `e8_ldlq` (`num_shells=2`) + SmoothQuant `smooth_scales`: **`100.0%` top-1 match (`cos_sim=1.0000`)**.
- **On-Disk Compression (RTX 5060 Ti)**:
  - `gpt2`: `474.70 MB` FP32 → **`210.11 MB`** (`2.26×` vs FP32, `15.12s`).
  - `DeepSeek-R1-Distill-Qwen-1.5B` (`quantize_lm_head=True`, `pack_int4=True`): `3389.53 MB` FP16 → **`1552.58 MB`** (`2.18×` vs FP16, `4.37×` vs FP32, `169.32s`).

## 7. Technical Papers (`docs/papers/`)
1. [QUIP_INCOHERENCE_E8.md](papers/QUIP_INCOHERENCE_E8.md)
2. [GPTQ_LDLQ_POLYTOPE.md](papers/GPTQ_LDLQ_POLYTOPE.md)
3. [SMOOTHQUANT_OUTLIER_SCALING.md](papers/SMOOTHQUANT_OUTLIER_SCALING.md)
4. [PLATOS_KEY_PROCRUSTES_ALIGNMENT.md](papers/PLATOS_KEY_PROCRUSTES_ALIGNMENT.md)
5. [LEECH24_GOLAY_QUANTIZATION.md](papers/LEECH24_GOLAY_QUANTIZATION.md)
6. [WSP_ZERO_GRADIENT_REPAIR.md](papers/WSP_ZERO_GRADIENT_REPAIR.md)
7. [TROPICAL_POLYTOPE_MOE_HOMOTOPY.md](papers/TROPICAL_POLYTOPE_MOE_HOMOTOPY.md)
8. [FORMAL_LEAN4_MATHLIB_GROUNDING.md](papers/FORMAL_LEAN4_MATHLIB_GROUNDING.md)
9. [SUBBIT_VS_LATTICE_CONVERGENCE.md](papers/SUBBIT_VS_LATTICE_CONVERGENCE.md)
10. [GROUPED_POLYTOPE_MOE.md](papers/GROUPED_POLYTOPE_MOE.md)
11. [MOLT_LOOPED_POLYTOPE_DEPTH.md](papers/MOLT_LOOPED_POLYTOPE_DEPTH.md)
12. [EMEANS_VORONOI_INIT.md](papers/EMEANS_VORONOI_INIT.md)
13. [E8_240_ROOT_1BPW_CODEBOOK.md](papers/E8_240_ROOT_1BPW_CODEBOOK.md)
14. [FUSED_TRITON_PACKED_POLYTOPE_KERNELS.md](papers/FUSED_TRITON_PACKED_POLYTOPE_KERNELS.md)
15. [PACKED_RUNTIME_AND_NATIVE_CPP_INFERENCE.md](papers/PACKED_RUNTIME_AND_NATIVE_CPP_INFERENCE.md)
16. [SENSITIVITY_SHELL_ALLOCATION_AND_EMBEDDING_QUANT.md](papers/SENSITIVITY_SHELL_ALLOCATION_AND_EMBEDDING_QUANT.md)
17. [PACKED_SUPERBLOCK_RUNTIME_AND_EMPIRICAL_POLYTOPE_EVAL.md](papers/PACKED_SUPERBLOCK_RUNTIME_AND_EMPIRICAL_POLYTOPE_EVAL.md)
18. [COALESCED_E8_TRITON_U4_SCALES_AND_1_5B_BENCHMARK.md](papers/COALESCED_E8_TRITON_U4_SCALES_AND_1_5B_BENCHMARK.md)
19. [LEECH24_U4_SCALES_ROWTILED_AND_MT_CPP_BENCH.md](papers/LEECH24_U4_SCALES_ROWTILED_AND_MT_CPP_BENCH.md)
20. [PERSISTENT_CPP_ROWPOOL_LEECH24_LDLQ_AND_SENSITIVITY_1_5B.md](papers/PERSISTENT_CPP_ROWPOOL_LEECH24_LDLQ_AND_SENSITIVITY_1_5B.md)
21. [AVX512_PACKED4_MMAP_AND_INFERENCE_MODE.md](papers/AVX512_PACKED4_MMAP_AND_INFERENCE_MODE.md)
22. [TRITON_3D_DISPATCH_AND_INLINE_AVX512_SCALED_PACKED4.md](papers/TRITON_3D_DISPATCH_AND_INLINE_AVX512_SCALED_PACKED4.md)
23. [ROW_TILED_PREFILL_TEMPLATIZED_AVX512_AND_DENSE_CUDA_CACHE.md](papers/ROW_TILED_PREFILL_TEMPLATIZED_AVX512_AND_DENSE_CUDA_CACHE.md)
24. [CUDAGRAPH_STATIC_KV_TRITON_SUBBIT_AND_OMP_AVX512.md](papers/CUDAGRAPH_STATIC_KV_TRITON_SUBBIT_AND_OMP_AVX512.md)
25. [CONCURRENT_SERVER_FUSED_TRITON_NORMS_AND_LATTICE_CUDAGRAPH.md](papers/CONCURRENT_SERVER_FUSED_TRITON_NORMS_AND_LATTICE_CUDAGRAPH.md)
26. [SDPA_GQA_FUSED_RESIDUAL_RMSNORM_AND_CONCURRENT_SSE.md](papers/SDPA_GQA_FUSED_RESIDUAL_RMSNORM_AND_CONCURRENT_SSE.md)
27. [CACHED_CUDAGRAPH_FP16_HEAD_2ROW_AVX512_AND_KEEPALIVE.md](papers/CACHED_CUDAGRAPH_FP16_HEAD_2ROW_AVX512_AND_KEEPALIVE.md)
28. [PREFILL_LAST_ONLY_INT32_DECODE_FUSED_2PATH_AND_SIGNAL_SERVER.md](papers/PREFILL_LAST_ONLY_INT32_DECODE_FUSED_2PATH_AND_SIGNAL_SERVER.md)
29. [CROSS_LAYER_RESIDUAL_RMSNORM_2PATH_PREFILL_AND_1100_TOKS.md](papers/CROSS_LAYER_RESIDUAL_RMSNORM_2PATH_PREFILL_AND_1100_TOKS.md)
30. [FUSED_2SHELL_E8_LEECH24_AND_WEFT_BENCH_DECODE_CLI.md](papers/FUSED_2SHELL_E8_LEECH24_AND_WEFT_BENCH_DECODE_CLI.md)
31. [END_TO_END_WEFT_ROUNDTRIP_VERIFICATION_GATE.md](papers/END_TO_END_WEFT_ROUNDTRIP_VERIFICATION_GATE.md)
