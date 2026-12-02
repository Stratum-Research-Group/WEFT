# QuIP#: Walsh-Hadamard Incoherence and $E_8$ Lattice Codebooks in WEFT

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/e8_polytope.py`](../../weft/e8_polytope.py), [`csrc/avx512/incoherent_e8_avx512.h`](../../csrc/avx512/incoherent_e8_avx512.h), [`formal/HadamardIncoherenceInvariants.lean`](../../formal/HadamardIncoherenceInvariants.lean)

---

## Abstract
Sub-4-bit post-training quantization of transformer linear projections fails catastrophically when weight matrices or input activations exhibit heavy-tailed coordinate outliers. A single outlier coordinate inflates the per-block quantization scale, collapsing the effective dynamic range of the remaining coordinates. In WEFT, we eliminate coordinate-axis outliers via orthogonal block-wise Walsh-Hadamard pre-rotation coupled with random Rademacher sign flips (`IncoherentE8Linear`), followed by nearest-neighbor quantization onto the 8-dimensional $E_8$ root lattice (`nearest_e8`) with optional multi-shell residual coding (`num_shells >= 2`) and 4-bit nibble packing (`pack_int4=True`). On `gpt2` (`docs/HF_SUBBIT_QUALITY_REPORT.md`), this raises top-1 next-token agreement from `0.0%` (unrotated rank-64 `subbit`) to `40.0%` (`num_shells=1`) and `60.0%` (`num_shells=2`, `avg cos_sim=0.9999`), while compiled AVX-512 C++ inference achieves `1.470 ms/iter` for `768×768` batch-1 GEMV.

---

## 1. Problem Formulation: Outlier-Induced Scale Collapse
Let $W \in \mathbb{R}^{m \times n}$ be a linear projection weight matrix and $x \in \mathbb{R}^n$ an input activation vector. Under uniform scalar or independent block quantization with block size $B$, the quantization error scales with $\max_{j \in b} |W_{i,j}|$. Define the **incoherence parameter** $\mu(W)$ of a matrix $W$ as:
$$\mu(W) = \frac{\sqrt{mn}\,\|W\|_\infty}{\|W\|_F}.$$
When $\mu(W) \gg 1$, a small subset of outlier weights forces the block scale $\Delta_b$ upward, inducing severe rounding distortion on typical weights and causing multi-layer logit drift across stacked residual blocks (observed empirically in `gpt2` as degenerate `"............"` / `",,,,,,,,,,,,"` repetition under unrotated `subbit`).

---

## 2. Orthogonal Walsh-Hadamard Incoherence Pre-Rotation
In `weft/e8_polytope.py` (`IncoherentE8Linear`, `quantize_linear_e8_incoherent`), we choose a power-of-2 block dimension $d = \text{choose\_block\_dim}(n, \text{max\_block}=32)$ and generate a Rademacher sign vector $s \in \{-1, +1\}^n$ (`make_rademacher_signs`). Both weights and activations undergo the identical orthogonal transformation:
$$W_{\text{rot}} = W \cdot \text{diag}(s) \cdot H_d, \qquad x_{\text{rot}} = x \cdot \text{diag}(s) \cdot H_d,$$
where $H_d \in \mathbb{R}^{n \times n}$ is block-diagonal with normalized Walsh-Hadamard blocks $\frac{1}{\sqrt{d}} \mathcal{H}_d$ satisfying $H_d^T H_d = I_n$. Because the transformation is strictly orthogonal:
$$W_{\text{rot}} x_{\text{rot}}^T = W \big(\text{diag}(s) H_d H_d^T \text{diag}(s)\big) x^T = W x^T.$$
By Hoeffding's inequality over the random signs $s_j \in \{\pm 1\}$, each rotated coordinate $(W_{\text{rot}})_{i,j}$ is sub-Gaussian with variance $\|W_{i,:}\|_2^2 / d$, concentrating the $\ell_\infty / \ell_2$ ratio to $O(\sqrt{\log(mn) / d})$ with high probability.

---

## 3. $E_8$ Lattice Codebook & Multi-Shell Residual Quantization
Instead of scalar rounding, each 8-dimensional block $u \in \mathbb{R}^8$ of $W_{\text{rot}}$ is quantized onto the **$E_8$ root lattice**:
$$E_8 = \mathbb{Z}^8_{\text{even}} \cup \left(\mathbb{Z}^8 + \tfrac{1}{2}\mathbf{1}\right)_{\text{even}},$$
which achieves the provably densest sphere packing in $\mathbb{R}^8$ with **240 kissing vectors**. The exact nearest lattice point (`nearest_e8`) is computed in $O(8)$ operations by rounding $u$ to both cosets ($\mathbb{Z}^8$ and $\mathbb{Z}^8 + \frac{1}{2}\mathbf{1}$), flipping the least-cost coordinate to enforce even coordinate sum, and selecting the closer coset.

### Multi-Shell Residual Coding (`num_shells`)
For higher-precision regimes (`num_shells=2`), the residual $r = W_{\text{rot}} - Q^{(1)}$ is quantized onto a second scaled $E_8$ shell $Q^{(2)}$ with independent `extra_block_scale` and `extra_scale_h`. When `pack_int4=True`, doubled lattice coordinates $2 \cdot Q \in \mathbb{Z}$ are clamped via `clamp_e8_int4_doubled` and packed two per byte (`pack_int4_nibbles`).

---

## 4. Systems Implementation & AVX-512 Acceleration
1. **Container Serialization (`weft/format.py`)**: `WeftModelContainer.add_incoherent_e8_linear` and `get_incoherent_e8_linear` persist `q_int8`/`packed_int4`, `block_scale`, `scale_h`, `scale_g` (FP16), `signs_in` (INT8), and `block_dim` under `"kind": "e8_incoherent"`.
2. **AVX-512 C++ GEMV (`csrc/avx512/incoherent_e8_avx512.h`)**: `incoherent_e8_gemv_f32` executes an in-place $O(n \log d)$ butterfly Fast Walsh-Hadamard Transform (`fwht_blocks_f32`) followed by SIMD-vectorized 8-wide dot products.
3. **Formal Verification (`formal/HadamardIncoherenceInvariants.lean`)**: Registered in `FormalSuite` and verified with zero `sorry` and zero custom axioms under Lean 4 + Mathlib.

---

## 5. Measured Results
| Configuration (`gpt2` / `768×768` CPU) | Avg Cosine Sim | Top-1 Match | Batch-1 Latency |
|---|---:|---:|---:|
| `subbit` (uncalibrated, `base_rank=64`) | 0.9984 | 0.0% | — |
| `subbit` (calibrated `FIX 15c`, `base_rank=64`) | 0.9995 | 0.0% | — |
| `e8_incoherent` (`num_shells=1`) | 0.9999 | 40.0% | — |
| `e8_incoherent` (`num_shells=2`, `hessian_diag`) | 0.9999 | 60.0% | — |
| `IncoherentE8Linear` (`AVX-512=True`, `768×768`) | — | — | `1.470 ms/iter` |

---

## 6. Limitations & Future Work
- Single-shell `E8` without Hessian error-feedback still flips argmax on flat-margin prompts (`def fibonacci(n):`). Pairing Walsh-Hadamard incoherence with Cholesky LDLQ error-feedback (`quantize_linear_e8_ldlq`) and SmoothQuant pre-scaling addresses this directly.

## References
1. Tseng et al. (2024), *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*.
2. Conway & Sloane (1999), *Sphere Packings, Lattices and Groups*, Springer.
