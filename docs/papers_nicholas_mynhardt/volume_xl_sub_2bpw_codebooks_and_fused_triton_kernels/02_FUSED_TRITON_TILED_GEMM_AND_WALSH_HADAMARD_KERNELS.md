# Volume XL: Sub-2-BPW Lattice Codebooks, Fused Triton Kernels, and Native C++ Parity
## Chapter 2: Fused Triton Tiled GEMM and Single-Kernel Walsh–Hadamard Transforms

**Author:** Nicholas Charles Mynhardt  
**Status:** Working draft — implemented in `weft/e8_polytope.py`, `weft/leech_polytope.py`, and `weft/incoherence_rotation.py`; verified on RTX 5060 Ti in `tests/test_e8_ldlq_quality.py`  

### Epistemological Trajectory
- **Stage 1 (Empirical Paradox):** Unpacking `uint8` nibble buffers into `reconstruct_weight()` on every forward pass wastes VRAM bandwidth and negates `packed_runtime=True` memory savings during CUDA prefill and decode.
- **Stage 2 (Physical Mechanism):** Tiling `BLOCK_B = 16` activation vectors across each output row in Triton (`_e8_packed_gemm_tiled_kernel`, `_e8_packed_u8_gemm_tiled_kernel`, `_e8_1bpw_gemm_tiled_kernel`, `_l24_packed_fp_kernel`) unpacks 4-bit nibbles and `uint8` superblock scales directly in 32-bit registers, while `_fwht_signs_kernel` fuses Rademacher sign scaling and block Hadamard multiplication into one GPU kernel.
- **Stage 3 (Verified Artifact):** Verified exact parity against PyTorch `reconstruct_weight()` and `fwht()` across `batch=1` and `batch=4`, `num_shells=1, 2`, and `u8_scales=True` (`test_triton_batched_gemm_cuda`, `test_triton_e8_packed_u8_scales_cuda`, `test_triton_leech24_and_fwht_cuda`).

### Lean Certification Anchor
Orthonormality and quantization-invariance bounds for Hadamard-rotated forward passes are machine-checked in [`formal/HadamardIncoherenceInvariants.lean`](../../../formal/HadamardIncoherenceInvariants.lean).
