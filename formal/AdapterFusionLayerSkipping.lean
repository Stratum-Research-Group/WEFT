import Mathlib

/-!
  # Formal Verification of AdapterFusionLayerSkipping (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of multi-adapter linear fusion and residual
  layer-skipping bounds for transformer inference.
-/

namespace Stratum.Universal.AdapterFusionLayerSkipping

/-- State of a fused base + dual-adapter layer at width `n`. -/
structure AdapterState (n : ℕ) where
  base : Fin n → ℝ
  adapterA : Fin n → ℝ
  adapterB : Fin n → ℝ

/-- Fused output of base activations plus scaled dual adapters. -/
def fusedOutput {n : ℕ} (s : AdapterState n) (α β : ℝ) (i : Fin n) : ℝ :=
  s.base i + α * s.adapterA i + β * s.adapterB i

/-- Residual layer-skipping operator: applies `delta` iff `keep = true`. -/
def skipResidual {n : ℕ} (x delta : Fin n → ℝ) (keep : Bool) (i : Fin n) : ℝ :=
  if keep then x i + delta i else x i

/-- Superposition linearity of fused adapter weights over `(α₁ + α₂, β₁ + β₂)`. -/
theorem adapter_fusion_superposition {n : ℕ} (s : AdapterState n)
    (α₁ α₂ β₁ β₂ : ℝ) (i : Fin n) :
    fusedOutput s (α₁ + α₂) (β₁ + β₂) i =
      s.base i + (α₁ * s.adapterA i + β₁ * s.adapterB i) +
        (α₂ * s.adapterA i + β₂ * s.adapterB i) := by
  unfold fusedOutput
  ring

/-- Skipping a layer (`keep = false`) acts as the exact identity on activations. -/
theorem layer_skip_identity {n : ℕ} (x delta : Fin n → ℝ) (i : Fin n) :
    skipResidual x delta false i = x i := rfl

/-- Non-negative residual updates preserve or increase activation values regardless of skipping. -/
theorem layer_acc_monotonic {n : ℕ} (x delta : Fin n → ℝ) (keep : Bool) (i : Fin n)
    (h_nonneg : 0 ≤ delta i) :
    x i ≤ skipResidual x delta keep i := by
  unfold skipResidual
  cases keep <;> simp [h_nonneg]

/-- Output magnitude under layer skipping is bounded by `|x i| + |delta i|`. -/
theorem skip_energy_bound_le {n : ℕ} (x delta : Fin n → ℝ) (keep : Bool) (i : Fin n) :
    |skipResidual x delta keep i| ≤ |x i| + |delta i| := by
  unfold skipResidual
  cases keep
  · simp [abs_nonneg]
  · simp only [ ↓reduceIte ]
    exact abs_add_le (x i) (delta i)

/-- Convex adapter fusion preserves uniform coordinate bounds `|a i| ≤ M, |b i| ≤ M`. -/
theorem convex_fusion_bounded {n : ℕ} (a b : Fin n → ℝ) (w₁ w₂ M : ℝ)
    (hw₁ : 0 ≤ w₁) (hw₂ : 0 ≤ w₂) (h_sum : w₁ + w₂ = 1)
    (ha : ∀ i, |a i| ≤ M) (hb : ∀ i, |b i| ≤ M) (i : Fin n) :
    |w₁ * a i + w₂ * b i| ≤ M := by
  calc
    |w₁ * a i + w₂ * b i|
        ≤ |w₁ * a i| + |w₂ * b i| := abs_add_le _ _
    _ = w₁ * |a i| + w₂ * |b i| := by
        rw [abs_mul, abs_mul, abs_of_nonneg hw₁, abs_of_nonneg hw₂]
    _ ≤ w₁ * M + w₂ * M := add_le_add
        (mul_le_mul_of_nonneg_left (ha i) hw₁)
        (mul_le_mul_of_nonneg_left (hb i) hw₂)
    _ = M := by
        have h : w₁ * M + w₂ * M = (w₁ + w₂) * M := by ring
        rw [h, h_sum, one_mul]

end Stratum.Universal.AdapterFusionLayerSkipping
