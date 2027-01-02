# GPTQ / LDLQ: Second-Order Hessian Error-Feedback for Polytope Quantization

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/e8_polytope.py`](../../weft/e8_polytope.py), [`weft/converter.py`](../../weft/converter.py), [`tests/test_e8_ldlq_quality.py`](../../tests/test_e8_ldlq_quality.py)

---

## Abstract
Independent block-wise lattice quantization minimizes the unweighted Frobenius norm $\|W - W_q\|_F^2$, implicitly assuming isotropic input activations. In real transformer layers, activations $X \in \mathbb{R}^{N \times n}$ are strongly anisotropic, meaning errors along high-energy singular directions of $X$ dominate output distortion. We implement **block-column LDLQ / GPTQ error-feedback** (`quantize_linear_e8_ldlq`) directly in Hadamard-rotated $E_8$ space, using a Cholesky factorization of the damped Hessian $H = \frac{1}{N} X_{\text{rot}}^T X_{\text{rot}} + \lambda I$ to propagate quantization residuals across 8-column $E_8$ blocks. Combined with 25-step scale-only AdamW calibration (`refit_polytope_scales_adamw`), `quantize_linear_e8_ldlq` strictly outperforms independent `quantize_linear_e8_incoherent` on anisotropic activation channels (`test_e8_ldlq_quality.py`).

---

## 1. Layer-Wise Second-Order Objective
Given calibration activations $X \in \mathbb{R}^{N \times n}$ and weight matrix $W \in \mathbb{R}^{m \times n}$, the true layer-wise squared output error is:
$$\mathcal{L}(W_q) = \|X W^T - X W_q^T\|_F^2 = \text{tr}\!\big((W - W_q)\, H\, (W - W_q)^T\big), \qquad H = \frac{1}{N} X^T X.$$
In Hadamard-rotated coordinates $W_{\text{rot}} = W D H_d$ and $X_{\text{rot}} = X D H_d$, the Hessian becomes $H_{\text{rot}} = \frac{1}{N} X_{\text{rot}}^T X_{\text{rot}}$. To guarantee positive-definiteness even when $N < n$ or rank-deficient channels occur, we apply adaptive Levenberg-Marquardt damping:
$$\tilde{H} = H_{\text{rot}} + \delta \cdot \overline{\text{diag}(H_{\text{rot}})} \cdot I_n, \qquad \delta = 10^{-2}.$$

---

## 2. Cholesky-Accelerated Block-Column LDLQ Algorithm
Explicitly inverting $\tilde{H}$ and sub-blocks $\tilde{H}^{-1}_{B,B}$ via `torch.linalg.inv` at every 8-column step is $O(n^3)$ per matrix and becomes a CPU bottleneck for `768×3072` MLP projections. Instead, `quantize_linear_e8_ldlq` computes a single Cholesky factorization $L L^T = \tilde{H}$ (`torch.linalg.cholesky`), obtains $\tilde{H}^{-1}$ via `torch.cholesky_inverse(L)`, and solves the $8 \times 8$ block system via `torch.linalg.solve`:

```text
Algorithm: quantize_linear_e8_ldlq(W, X_calib, lattice_gain=1.5, damping=1e-2)
1. Optional SmoothQuant pre-scaling: W <- W * diag(s), X <- X / diag(s)
2. Rotate into incoherent coordinates: W_rot, X_rot via Rademacher + FWHT
3. Compute damped Hessian H_tilde = (X_rot^T X_rot)/N + damping * mean(diag(H)) * I
4. L = cholesky(H_tilde); H_inv = cholesky_inverse(L)
5. For each 8-column block B = [b_start, b_end):
     a. Compute E8 block scale b_scale = ||W_blk||_row / (sqrt(8) * lattice_gain)
     b. Quantize Q_blk = nearest_e8(W_blk / b_scale) * b_scale
     c. Residual err = W_blk - Q_blk
     d. Update remaining columns b_end..n:
        gain = solve(H_inv[B, B] + 1e-6*I, H_inv[B, b_end:])
        W_rot[:, b_end:] <- W_rot[:, b_end:] - err @ gain
6. Pack into IncoherentE8Linear via quantize_linear_e8(..., pack_int4=pack_int4)
```

---

## 3. Scale-Only Post-Quantization Refit & Converter Integration
Because Step 6 packs the compensated `W_rot` into FP16 `block_scale`, `scale_h`, and `scale_g`, we optionally follow `quantize_linear_e8_ldlq` with `refit_polytope_scales_adamw(layer, W, X_calib, steps=20)` (`weft/calibration.py`), which optimizes only the continuous scale parameters against $X_{\text{calib}} W^T$ while keeping discrete $E_8$ lattice indices frozen.

In `weft/converter.py`, `convert_model_to_weft(..., quant_mode="e8_ldlq", calib_inputs=..., pack_int4=..., use_smoothquant=...)` automatically dispatches to `quantize_linear_e8_ldlq` + `refit_polytope_scales_adamw` whenever `calib_inputs` is present for a layer, and falls back cleanly to `quantize_linear_e8_incoherent` otherwise.

---

## 4. Verification
All 4 tests in `tests/test_e8_ldlq_quality.py` pass (`17.31s`), verifying:
- `test_e8_ldlq_reduces_anisotropic_output_mse`: `quantize_linear_e8_ldlq` + `refit_polytope_scales_adamw` achieves strictly lower output MSE than `quantize_linear_e8_incoherent` when channels `0..7` have $8\times$ variance.
- `test_convert_model_e8_ldlq_e2e` and `test_convert_model_e8_ldlq_pack_int4`: full `.weft` save/load roundtrip with `pack_int4=True`.
- `test_e8_ldlq_smoothquant`: end-to-end stability with `use_smoothquant=True` at $12\times$ channel skew.

## References
1. Frantar et al. (2023), *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, ICLR.
2. Tseng et al. (2024), *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*.
