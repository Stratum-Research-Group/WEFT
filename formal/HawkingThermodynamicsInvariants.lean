import Mathlib

/-!
  # Formal Verification of HawkingThermodynamicsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bekenstein-Hawking black hole thermodynamics:
  horizon entropy `S_BH = A / (4 G ℏ) ∝ M²`, Hawking temperature
  `T_H ∝ 1 / M`, and Hawking area theorem `A_f ≥ A_1 + A_2`.
-/

namespace Stratum.Universal.HawkingThermodynamicsInvariants

/-- Bekenstein-Hawking entropy `S_BH = k_S * M²` for black hole mass `M > 0`. -/
def bekensteinEntropy (kS M : ℝ) : ℝ :=
  kS * M ^ 2

/-- Hawking temperature `T_H = k_T / M` inversely proportional to mass `M > 0`. -/
noncomputable def hawkingTemperature (kT M : ℝ) : ℝ :=
  kT / M

theorem bekensteinEntropy_pos {kS M : ℝ} (hk : 0 < kS) (hM : 0 < M) :
    0 < bekensteinEntropy kS M := by
  unfold bekensteinEntropy
  exact mul_pos hk (sq_pos_of_ne_zero (ne_of_gt hM))

theorem hawkingTemperature_decreases_with_mass {kT M₁ M₂ : ℝ}
    (hk : 0 < kT) (h1 : 0 < M₁) (hle : M₁ ≤ M₂) :
    hawkingTemperature kT M₂ ≤ hawkingTemperature kT M₁ := by
  unfold hawkingTemperature
  exact div_le_div_of_nonneg_left (le_of_lt hk) h1 hle

theorem hawking_area_theorem_entropy_add {kS M1 M2 Mf : ℝ}
    (hk : 0 ≤ kS) (harea : M1 ^ 2 + M2 ^ 2 ≤ Mf ^ 2) :
    bekensteinEntropy kS M1 + bekensteinEntropy kS M2 ≤ bekensteinEntropy kS Mf := by
  unfold bekensteinEntropy
  nlinarith

theorem first_law_bh_heat_pos {TH dS : ℝ} (hT : 0 < TH) (hS : 0 < dS) :
    0 < TH * dS :=
  mul_pos hT hS

end Stratum.Universal.HawkingThermodynamicsInvariants
