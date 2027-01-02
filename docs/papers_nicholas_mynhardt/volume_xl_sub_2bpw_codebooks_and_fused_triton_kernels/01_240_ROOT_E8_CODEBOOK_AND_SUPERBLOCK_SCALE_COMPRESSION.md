# Volume XL: Sub-2-BPW Lattice Codebooks, Fused Triton Kernels, and Native C++ Parity
## Chapter 1: 240-Root $E_8$ Codebooks and Hierarchical Superblock Scale Compression

**Author:** Nicholas Charles Mynhardt  
**Status:** Working draft — implemented in `weft/e8_polytope.py`, `weft/format.py`, and `weft/converter.py`; verified by `tests/test_e8_ldlq_quality.py`  

### Epistemological Trajectory
- **Stage 1 (Empirical Paradox):** Packed 4-bit $E_8$ quantization (`4.0 BPW` coordinates) paired with per-8-element `float16` block scales (`2.0 BPW`) costs `12.0 BPW` at 2 shells—only 25% smaller than FP16, and 3-shell sensitivity promotion on `lm_head` (`18.0 BPW`) actually exceeds FP16.
- **Stage 2 (Physical Mechanism):** Replacing 8 individual 4-bit coordinates with a single `uint8` index into the $240$ minimal roots of $\Phi(E_8)$ (norm$^2 = 2$) reduces coordinate storage to $1.0\text{ BPW}$, while grouping 8 consecutive blocks ($64$ weights) under a `float16` super-scale and `uint8` micro-scales reduces scale storage from $2.0\text{ BPW}$ to $1.25\text{ BPW}$ per shell.
- **Stage 3 (Verified Artifact):** `E8Codebook1BPWLinear`, `IncoherentE8_1BPWLinear`, `quantize_block_scales_u8`, and true-residual 2-shell `quantize_linear_e8_1bpw_ldlq` shrink `DeepSeek-R1-Distill-Qwen-1.5B` to `1215.67 MB` (`1.223 GiB` VRAM) and `gpt2` (2-shell + `int4` embeddings) to `191.79 MB` (`0.12 GiB` VRAM).

### Mathematical Formulation
1. **Minimal Root Codebook:** $\Phi(E_8)$ comprises $112$ integer roots $(\pm 1, \pm 1, 0^6)$ and $128$ spinor roots $(\pm \frac{1}{2})^8$ with even parity of minus signs, padded to $256$ entries with $0$ and $15$ axis vectors.
2. **True-Residual Multi-Shell LDLQ:** Given unquantized rotated weights $W_{\text{rot,orig}}$ and shell-0 LDLQ reconstruction $\hat{W}_0$, secondary shells $s \ge 1$ fit $W_{\text{rot,orig}} - \sum_{k < s} \hat{W}_k$ so error-feedback compensation in shell 0 does not zero out residual capacity.

### Lean Certification Anchor
Lattice covering and bitboard packing invariants are machine-checked with zero `sorry` and zero custom axioms in [`formal/LatticeQuantizationInvariants.lean`](../../../formal/LatticeQuantizationInvariants.lean) and [`formal/HadamardIncoherenceInvariants.lean`](../../../formal/HadamardIncoherenceInvariants.lean).
