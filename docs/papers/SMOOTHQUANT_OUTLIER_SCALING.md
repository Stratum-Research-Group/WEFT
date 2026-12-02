# SmoothQuant: Migrating Activation Outliers for Polytope & Sub-Bit Models

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/calibration.py`](../../weft/calibration.py), [`weft/e8_polytope.py`](../../weft/e8_polytope.py), [`weft/converter.py`](../../weft/converter.py)

---

## Abstract
Even with Walsh-Hadamard pre-rotation, extreme channel-wise activation outliers in transformer FFN and attention projections ($10\times$–$100\times$ larger than median channels) skew the second-order Hessian $\tilde{H} = \frac{1}{N} X^T X$ and degrade low-bit precision. We integrate SmoothQuant per-channel outlier migration (`compute_smoothquant_scales`) into WEFT's calibration and `e8_ldlq` pipeline, balancing quantization difficulty between activations and weights prior to Hadamard rotation and lattice projection.

---

## 1. Mathematical Formulation
For any linear layer $Y = X W^T$ with $X \in \mathbb{R}^{N \times n}$ and $W \in \mathbb{R}^{m \times n}$, introducing any positive diagonal vector $s \in \mathbb{R}^n_+$ leaves the exact FP32 computation invariant:
$$Y = \big(X \cdot \text{diag}(s)^{-1}\big) \cdot \big(\text{diag}(s) \cdot W^T\big) = \hat{X} \hat{W}^T.$$
Following Xiao et al. (ICML 2023), we choose $s_j$ to migrate a fraction $\alpha \in [0, 1]$ of the activation dynamic range into the weights:
$$s_j = \text{clip}\!\left(\frac{(\max_i |X_{i,j}|)^\alpha}{(\max_r |W_{r,j}|)^{1-\alpha}},\; 10^{-3},\; 10^3\right).$$
When $\alpha = 0.5$, $\hat{X}$ and $\hat{W}$ share identical per-channel peak magnitudes, preventing single-channel spikes from dominating either the Hadamard block norm or the Hessian condition number $\kappa(\tilde{H})$.

---

## 2. Implementation in WEFT
1. **`compute_smoothquant_scales(W, X_calib, alpha=0.5)` (`weft/calibration.py`)**: Computes $s \in \mathbb{R}^n_+$ clamped to $[10^{-3}, 10^3]$ with $10^{-5}$ floor guards against dead channels.
2. **Closed-Form Row-Scale Refit (`refit_row_scales_closed_form`, `FIX 15c`)**: Complements input-channel migration by fitting per-row output gains $\gamma_i = \frac{\langle \hat{y}_i, y_i\rangle}{\|\hat{y}_i\|_2^2} \in [0.25, 4.0]$ into `scale_h`.
3. **Pipeline Integration (`weft/e8_polytope.py`, `weft/converter.py`)**: Exposed via `use_smoothquant: bool = False` in both `quantize_linear_e8_ldlq` and `convert_model_to_weft(..., quant_mode="e8_ldlq")`.

---

## 3. Verification
- `test_compute_smoothquant_scales` (`tests/test_converter_calibration_e2e.py`): Confirms that channels with $100\times$ activation magnitude receive strictly larger migration scales ($s_{[:4]}.\min() > s_{[4:]}.\max()$).
- `test_e8_ldlq_smoothquant` (`tests/test_e8_ldlq_quality.py`): Verifies finite, well-conditioned inference under $12\times$ skewed activation channels.

## References
1. Xiao et al. (2023), *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, ICML.
2. Lin et al. (2024), *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression*, MLSys.
