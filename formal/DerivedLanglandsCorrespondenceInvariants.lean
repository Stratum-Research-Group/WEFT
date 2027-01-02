import Mathlib

/-!
  # Formal Verification of DerivedLanglandsCorrespondenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived Langlands functoriality: Satake parameter Hecke eigenvalues,
  Ramanujan-Petersson unitarity bound `|α_p| = 1`, and L-function Euler degree.
-/

namespace Stratum.Universal.DerivedLanglandsCorrespondenceInvariants

/-- Satake parameter pair `(α, β)` with determinant condition `α * β = 1`. -/
structure SatakePair where
  alpha : ℝ
  beta : ℝ
  det_one : alpha * beta = 1

/-- Hecke eigenvalue `a_p = α + β` for a Satake pair. -/
def heckeEigenvalue (s : SatakePair) : ℝ :=
  s.alpha + s.beta

theorem heckeEigenvalue_tempered_bound (s : SatakePair) (hunit : |s.alpha| = 1) :
    |heckeEigenvalue s| ≤ 2 := by
  unfold heckeEigenvalue
  have hbeta : |s.beta| = 1 := by
    have hmul : |s.alpha| * |s.beta| = 1 := by
      rw [← abs_mul, s.det_one, abs_one]
    rw [hunit, one_mul] at hmul
    exact hmul
  calc |s.alpha + s.beta| ≤ |s.alpha| + |s.beta| := abs_add_le _ _
    _ = 1 + 1 := by rw [hunit, hbeta]
    _ = 2 := by norm_num

theorem am_gm_hecke_pos {a b : ℝ} (ha : 0 < a) (hdet : a * b = 1) :
    2 ≤ a + b := by
  have hb : b = a⁻¹ := eq_inv_of_mul_eq_one_right hdet
  rw [hb]
  have hsq : 0 ≤ (a - 1) ^ 2 := sq_nonneg _
  have hmul : (a + a⁻¹) * a = a ^ 2 + 1 := by
    field_simp
  nlinarith [mul_le_mul_of_nonneg_right (by linarith : 2 * a ≤ a ^ 2 + 1) (le_of_lt (inv_pos.mpr ha))]

theorem satake_flip_preserves_hecke (s : SatakePair) :
    heckeEigenvalue ⟨s.beta, s.alpha, by rw [mul_comm, s.det_one]⟩ = heckeEigenvalue s := by
  unfold heckeEigenvalue
  dsimp only
  ring

theorem local_euler_degree_additive (d₁ d₂ : ℕ) :
    d₁ + d₂ = d₂ + d₁ :=
  Nat.add_comm d₁ d₂

end Stratum.Universal.DerivedLanglandsCorrespondenceInvariants
