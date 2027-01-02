# Fused Triton Tiled GEMM and Walsh-Hadamard Incoherence Kernels for Packed Polytope Inference

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/e8_polytope.py`](../../weft/e8_polytope.py), [`weft/leech_polytope.py`](../../weft/leech_polytope.py), [`weft/incoherence_rotation.py`](../../weft/incoherence_rotation.py), [`tests/test_e8_ldlq_quality.py`](../../tests/test_e8_ldlq_quality.py)

---

## Abstract
Materializing `reconstruct_weight()` on every forward pass negates the VRAM savings of `packed_runtime=True` during CUDA inference. We implement **register-tiled fused Triton GEMM kernels** (`BLOCK_B = 16`) for packed 4-bit $E_8$ (`_e8_packed_gemm_tiled_kernel` and `_e8_packed_u8_gemm_tiled_kernel`), 240-root $E_8$ codebooks (`_e8_1bpw_gemm_tiled_kernel`), and Construction-B Leech-24 lattices (`_l24_packed_fp_kernel`), together with a **single-kernel Triton Walsh-Hadamard transform** (`_fwht_signs_kernel`). Together, these kernels execute prefill (`batch >= 1`) and decode (`batch = 1`) directly from `uint8` packed buffers and `uint8` superblock scales without allocating temporary weight matrices.

---

## 1. Tiled Int4-Nibble & `uint8` Superblock GEMM
Each Triton program `(b_blk, row)` loads a tile of `BLOCK_B = 16` activation vectors in registers and streams across `num_blocks` weight blocks:
1. **Sign-extended nibble unpacking:** For `E8PolytopeLinear` ($4$ bytes/block) and `Leech24PolytopeLinear` ($12$ bytes/block), each packed byte `byte_val` is decoded branchlessly in 32-bit registers:
   $$\text{lo} = \frac{(\text{byte\_val} \ \& \ \texttt{0x0F}) \ll 28}{2^{28}}, \qquad \text{hi} = \frac{((\text{byte\_val} \gg 4) \ \& \ \texttt{0x0F}) \ll 28}{2^{28}}.$$
2. **Direct `bs_u8` + `super_scale` scaling:** In `_e8_packed_u8_gemm_tiled_kernel`, block scales are reconstructed on-the-fly as `bs = (bs_u8[row, blk] / 255.0) * super_scale[row, blk // 8]`, eliminating host-side `dequantize_block_scales_u8` allocations.
3. **Multi-shell accumulation:** `E8PolytopeLinear.forward`, `E8Codebook1BPWLinear.forward`, and `Leech24PolytopeLinear.forward` loop over primary and `extra_packed_*` shells cleanly.

---

## 2. Single-Kernel Triton Walsh-Hadamard Transform
In `weft/incoherence_rotation.py`, PyTorch `fwht` launches $\log_2 B$ sequential reshape/stack kernels ($5$ launches for $B=32$). On CUDA inference (`_try_triton_incoherence`), we cache the orthonormal Hadamard matrix $H_B \in \mathbb{R}^{B \times B}$ and fuse Rademacher sign multiplication with the $B \times B$ block transform in a single Triton kernel (`_fwht_signs_kernel`).

---

## 3. Verification
All Triton kernels are verified against exact PyTorch `reconstruct_weight()` and `fwht()` references on RTX 5060 Ti (`batch=1` and `batch=4`, `num_shells=1, 2`, `u8_scales=True`) in `tests/test_e8_ldlq_quality.py` (`test_triton_e8_packed_gemv_cuda`, `test_triton_e8_2shell_and_1bpw_cuda`, `test_triton_batched_gemm_cuda`, `test_triton_e8_packed_u8_scales_cuda`, `test_triton_leech24_and_fwht_cuda`).
