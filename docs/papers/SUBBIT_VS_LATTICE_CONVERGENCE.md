# Empirical Post-Mortem: Why Uncalibrated Rank-64 Sub-Bit Collapses and How $E_8$ + LDLQ Recovers

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`scripts/eval_hf_subbit_quality.py`](../../scripts/eval_hf_subbit_quality.py), [`docs/HF_SUBBIT_QUALITY_REPORT.md`](../HF_SUBBIT_QUALITY_REPORT.md), [`weft/converter.py`](../../weft/converter.py)

---

## Abstract
When deploying sub-bit quantized language models on real prompts, naive rank-64 ternary factorization (`subbit`) collapses into degenerate token repetition (`"............"` or `",,,,,,,,,,,,"`, `0.0%` top-1 agreement on `gpt2`). This technical note documents the root causes observed in `gpt2` (`48` `Conv1D` transformer projections) and quantifies the recovery achieved by closed-form row-scale calibration (`FIX 15c`), Walsh-Hadamard incoherence (`e8_incoherent`), multi-shell $E_8$ coding (`num_shells=2`), and Cholesky LDLQ error-feedback (`e8_ldlq`).

---

## 1. Root Cause of `subbit` Degeneration
1. **Unrotated Weight Outliers**: Without Walsh-Hadamard pre-rotation, outlier weight channels dominate block scales and crush low-rank ternary factors.
2. **Capacity Bottleneck on Wide MLPs**: Rank-64 factorization on `768×3072` MLP projections (`mlp.c_fc`, `mlp.c_proj`) discards too much spectral energy.
3. **Compounding Scale Drift Across 12 Layers**: Even when `avg cos_sim` at the final logits appears high (`0.9984` uncalibrated, `0.9995` with `FIX 15c`), accumulated residual-stream drift across 12 layers pushes the hidden state into a degenerate attractor (`top1_match = 0.0%`).

---

## 2. Quantitative Recovery Progression on `gpt2`
| Mode | Calibration / Shells | Avg Logit Cos Sim | Top-1 Match | Qualitative Generation |
|---|---|---:|---:|---|
| `subbit` (`base_rank=64`) | None | 0.9984 | 0.0% | Degenerate (`"............"`, `"movie movie..."`) |
| `subbit` (`base_rank=64`) | `FIX 15c` (`calib_inputs`) | 0.9995 | 0.0% | Degenerate (`",,,,,,,,,,,,"`) |
| `e8_incoherent` | `num_shells=1` | 0.9999 | **40.0%** | Coherent on high-margin prompts |
| `e8_incoherent` | `num_shells=2` + `hessian_diag` | 0.9999 | **60.0%** | Coherent on 3/5 prompts (`The capital of France is...`) |

---

## 3. Architectural Takeaway
Low-rank ternary `subbit` should be reserved for narrow/rank-compressible projections or paired with higher rank (`>= 256`), whereas **`e8_incoherent` / `e8_ldlq` (`num_shells=2`)** and **`leech24`** provide full-rank lattice expressiveness with hardware-friendly AVX-512 GEMV execution.
