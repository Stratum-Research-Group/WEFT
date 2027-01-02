# Plato's Key: Closed-Form Procrustes Alignment for Polytope Hidden States

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/calibration.py`](../../weft/calibration.py), [`tests/test_converter_calibration_e2e.py`](../../tests/test_converter_calibration_e2e.py)

---

## Abstract
Diagonal post-scaling (`scale_h`) corrects per-channel magnitude drift after low-bit quantization, but cannot correct **cross-channel rotational drift** in transformer hidden states. Motivated by *Plato's Key* (Hazy Research, 2026) and *The Platonic Representation Hypothesis in Jacobian-Space* (`arXiv:2611.33304`), we implement `procrustes_align_activations` in `weft/calibration.py`: a closed-form orthogonal Procrustes rotation $R \in O(d)$ plus global scalar $\alpha \in \mathbb{R}$ computed via a single SVD without gradient descent. On rotated and scaled hidden-state manifolds, `procrustes_align_activations` recovers the reference representation to `< 1e-5` MSE.

---

## 1. Beyond Diagonal Scaling: Rotational Drift in Polytope Layers
When a linear layer $W \in \mathbb{R}^{m \times d}$ is quantized onto a discrete polytope lattice (`E8` or `Λ₂₄`), the output hidden state $H_q = X W_q^T \in \mathbb{R}^{N \times d}$ differs from the FP32 teacher state $H_{\text{ref}} = X W^T$ by both per-axis scaling and cross-axis angular rotation. Across $L$ stacked transformer layers, small angular misalignments rotate the residual stream away from the downstream layer's attention/MLP decision boundaries.

---

## 2. Closed-Form Orthogonal Procrustes + Global Scale
Given quantized hidden states $H_q \in \mathbb{R}^{N \times d}$ and FP32 reference states $H_{\text{ref}} \in \mathbb{R}^{N \times d}$, we solve the coupled Procrustes-scaling problem:
$$\min_{R \in O(d),\; \alpha \in \mathbb{R}} \|\alpha H_q R - H_{\text{ref}}\|_F^2.$$
1. **Orthogonal Rotation $R$**: Compute the thin SVD of the cross-covariance matrix $M = H_q^T H_{\text{ref}} = U \Sigma V^T$. By Schönemann's theorem, the optimal orthogonal matrix is:
   $$R^* = U V^T \in O(d).$$
2. **Optimal Global Scale $\alpha$**: Holding $R^*$ fixed, differentiating $\|\alpha (H_q R^*) - H_{\text{ref}}\|_F^2$ with respect to $\alpha$ yields the closed-form projection:
   $$\alpha^* = \frac{\langle H_q R^*,\, H_{\text{ref}}\rangle}{\|H_q R^*\|_F^2}.$$

---

## 3. Synergy with Lattice Invariance & Cross-Model Bridging
Because both $E_8$ and $\Lambda_{24}$ are rotation-invariant sphere packings (and `IncoherentE8Linear` already operates in Walsh-Hadamard rotated coordinates), composing an orthogonal Procrustes map $R^*$ with `scale_h` preserves lattice structure while aligning hidden-state geometry across quantized layers—or even across distinct frozen model backbones (`arXiv:2611.33304`).

---

## 4. Verification
`test_procrustes_align_activations` (`tests/test_converter_calibration_e2e.py`) generates random $32 \times 16$ hidden states transformed by an arbitrary QR-orthogonal matrix $Q \in O(16)$ and scale $2.5$, and verifies that `procrustes_align_activations(H_q, H_ref)` recovers $H_{\text{ref}}$ with `MSE < 1e-5`.

## References
1. Hazy Research (2026), *Plato's Key: Frozen LLMs Can Share Representations via Procrustes Alignment*.
2. Murphy & Brostow (2026), *The Platonic Representation Hypothesis in Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation*, `arXiv:2611.33304`.
