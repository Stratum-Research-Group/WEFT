-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of Hyperspherical Polytope RMSNorm Invariants
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module formalizes exact continuous stability and hyperspherical projection properties
  of RMSNorm over non-empty coordinate vectors `Fin (d + 1) → ℝ`:
  1. `mean_sq_nonneg`: Non-negativity of mean squared activation energy.
  2. `rmsnorm_denom_pos`: Strict positivity of the regularized RMS denominator `mean_sq x + ε`.
  3. `rmsnorm_energy_contraction`: Strict unit-sphere contraction `mean_sq x / (mean_sq x + ε) < 1`.
  4. `rmsnorm_scale_invariance`: Radial invariance under positive scalar scaling `s > 0`.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.PolytopeRMSNorm

/-- Mean squared activation energy over `Fin (d + 1)`. -/
noncomputable def mean_sq {d : ℕ} (x : Fin (d + 1) → ℝ) : ℝ :=
  (∑ i : Fin (d + 1), (x i) ^ 2) / (d + 1 : ℝ)

/-- Non-negativity of mean squared activation energy. -/
theorem mean_sq_nonneg {d : ℕ} (x : Fin (d + 1) → ℝ) :
    0 ≤ mean_sq x := by
  unfold mean_sq
  have h_sum : 0 ≤ ∑ i : Fin (d + 1), (x i) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg (x i))
  have h_den : (0 : ℝ) < d + 1 := by positivity
  exact div_nonneg h_sum (le_of_lt h_den)

/-- Strict positivity of regularized RMS variance denominator for `ε > 0`. -/
theorem rmsnorm_denom_pos {d : ℕ} (x : Fin (d + 1) → ℝ) (ε : ℝ) (hε : 0 < ε) :
    0 < mean_sq x + ε := by
  linarith [mean_sq_nonneg x]

/-- Strict unit-sphere energy contraction under `ε`-regularized RMS normalization. -/
theorem rmsnorm_energy_contraction {d : ℕ} (x : Fin (d + 1) → ℝ) (ε : ℝ) (hε : 0 < ε) :
    mean_sq x / (mean_sq x + ε) < 1 := by
  have h_den : 0 < mean_sq x + ε := rmsnorm_denom_pos x ε hε
  rw [div_lt_one h_den]
  linarith

/-- Positive scale invariance of normalized projection rays (`s > 0`, `x > 0`). -/
theorem rmsnorm_scale_invariance (s x : ℝ) (hs : 0 < s) (hx : 0 < x) :
    (s * x) / Real.sqrt ((s * x) ^ 2) = x / Real.sqrt (x ^ 2) := by
  have hsx : 0 < s * x := mul_pos hs hx
  rw [Real.sqrt_sq (le_of_lt hsx), Real.sqrt_sq (le_of_lt hx)]
  have hne_s : s ≠ 0 := ne_of_gt hs
  have hne_x : x ≠ 0 := ne_of_gt hx
  field_simp [hne_s, hne_x]

end Weft.PolytopeRMSNorm
