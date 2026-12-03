# Packed Superblock Runtimes, SmoothQuant-Fused Triton FWHT, and Empirical Polytope Evaluation

## Abstract
We close the remaining memory-layout and kernel-fusion gaps across WEFT's $E_8$ and Leech-24 ($\Lambda_{24}$) runtimes, unify `bits_per_weight()` and CLI/fidelity reporting across all polytope layer types, and report empirical `gpt2` (`num_shells=2`, SmoothQuant) quality measurements comparing `e8_1bpw_ldlq` against `leech24_incoherent`.

## 1. Packed `uint8` Superblock Scales in C++ and Triton
Previously, the C++ loader (`csrc/cli/weft_container.h`) dequantized `(bs_u8, super_scale)` into a full `std::vector<float> block_scale` during `.weft` loading—and for Leech-24, replicated each 24-weight scale $3\times$ across the underlying $E_8$ sub-blocks (`12` bytes per 24-weight block).

We now store `bs_u8` (`uint8_t`) and `super_scale` (`float` decoded from FP16) directly on `E8Shell` for both `e8_polytope`/`e8_incoherent` (`load_bs`) and `leech24_polytope`/`leech24_incoherent` (`load_bs24`), decoding on-the-fly in `E8Linear::gemv` into a `thread_local` scratch buffer:
- **$E_8$ scale RAM reduction:** $4\times$ (`4` bytes FP32 $\to$ `1` byte `uint8` + amortized `2` bytes per 8 blocks).
- **Leech-24 scale RAM reduction:** $12\times$ (`12` bytes $\to$ `1` byte per 24-weight block).
- **Triton Leech-24 parity:** `_l24_packed_u8_kernel` in `weft/leech_polytope.py` reads `bs_u8` and `super_scale` directly inside Triton registers during the tiled int4-nibble GEMM.

## 2. Fused SmoothQuant + Rademacher + Walsh-Hadamard Kernels
In `weft/incoherence_rotation.py`:
- **`_fwht_signs_kernel` (`HAS_SQ`):** Optionally loads `smooth_scales`, computes `xv = xv / sqv` and `xs = xv * sv` in registers before multiplying by the cached $H_B$ block matrix, eliminating the separate global memory division pass in `IncoherentE8Linear`, `IncoherentE8_1BPWLinear`, and `IncoherentLeech24Linear`.
- **`_inv_fwht_signs_kernel`:** Fuses $H_B y \odot s$ in Triton for `invert_incoherence_transform` during weight reconstruction on CUDA.

## 3. Unified `bits_per_weight()`, CLI, and Fidelity Diagnostics
- Implemented `bits_per_weight()` across `IncoherentE8Linear`, `E8Codebook1BPWLinear`, `IncoherentE8_1BPWLinear`, `Leech24PolytopeLinear`, and `IncoherentLeech24Linear`, enabling `UniversalSubBitModel.summary()` and `weft/eval_fidelity.py` (`sqnr_db`, `relative_frobenius_error`, `cosine_similarity`) across all polytope modes.
- Added `e8_layers` support to `weft inspect`, `weft bench`, and `weft eval` in `weft/cli.py`.
- Extended `scripts/eval_hf_subbit_quality.py` with `e8_1bpw_ldlq`, `leech24_incoherent`, next-token KL divergence, and perplexity (`PPL`) reporting.

## 4. Empirical `gpt2` Quality (`num_shells=2`, SmoothQuant)
Evaluated on `gpt2` via `scripts/eval_hf_subbit_quality.py` (CPU FP32 reference vs quantized):

| Mode | Avg Logit Cos Sim | Top-1 Match |
|---|---:|---:|
| `e8_1bpw_ldlq` (`num_shells=2`) | `0.9999` | `40.0%` (2/5) |
| `leech24_incoherent` (`num_shells=2`) | `1.0000` | `80.0%` (4/5) |
