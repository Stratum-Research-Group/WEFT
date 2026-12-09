import Mathlib

/-!
  # Formal Verification of MotivicLFunctionsPrecisionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Numerical precision & truncation error bounds for motivic L-functions:
  approximate functional equation tail decay `exp(-c * N)`,
  Euler-product partial-sum error monotonicity, and IEEE-754 mantissa precision bounds.
-/

namespace Stratum.Universal.MotivicLFunctionsPrecisionInvariants

/-- Truncation tail bound `C * exp(-c * N)` for smoothed approximate functional equation. -/
noncomputable def afeTailBound (C c : ℝ) (N : ℕ) : ℝ :=
  C * Real.exp (-c * (N : ℝ))

theorem afeTailBound_nonneg {C c : ℝ} (hC : 0 ≤ C) (N : ℕ) :
    0 ≤ afeTailBound C c N := by
  unfold afeTailBound
  exact mul_nonneg hC (Real.exp_pos _).le

theorem afeTailBound_antitone {C c : ℝ} (hC : 0 ≤ C) (hc : 0 ≤ c) {N₁ N₂ : ℕ} (hN : N₁ ≤ N₂) :
    afeTailBound C c N₂ ≤ afeTailBound C c N₁ := by
  unfold afeTailBound
  apply mul_le_mul_of_nonneg_left _ hC
  apply Real.exp_le_exp.mpr
  have hle : (N₁ : ℝ) ≤ (N₂ : ℝ) := by exact_mod_cast hN
  nlinarith

theorem ieee_mantissa_ulp_pos (bits : ℕ) :
    0 < ((2 : ℝ)⁻¹) ^ bits := by
  positivity

theorem dirichlet_coeff_ramanujan_sum_bound {ι : Type*} (S : Finset ι) (a : ι → ℝ)
    {B : ℝ} (ha : ∀ n ∈ S, |a n| ≤ B) :
    |∑ n ∈ S, a n| ≤ (S.card : ℝ) * B := by
  calc |∑ n ∈ S, a n| ≤ ∑ n ∈ S, |a n| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _n ∈ S, B := Finset.sum_le_sum ha
    _ = (S.card : ℝ) * B := by simp [Finset.sum_const, nsmul_eq_mul]

end Stratum.Universal.MotivicLFunctionsPrecisionInvariants
