import Mathlib

/-!
  # Formal Verification of ThermodynamicUncertaintyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of the Thermodynamic Uncertainty Relation (TUR):
  precision-dissipation trade-off `⟨J⟩² / Var(J) ≤ Σ / 2`, zero-dissipation
  vanishing current, and strict positivity of variance under non-zero current.
-/

namespace Stratum.Universal.ThermodynamicUncertaintyInvariants

/-- Thermodynamic Uncertainty Relation (TUR) state with current `J`,
    fluctuation variance `Var(J)`, and entropy production `Σ > 0`. -/
structure TURState where
  meanCurrent : ℝ
  variance : ℝ
  entropyProd : ℝ
  h_var : 0 ≤ variance
  h_ent : 0 < entropyProd
  h_tur : 2 * meanCurrent ^ 2 ≤ variance * entropyProd

/-- Precision-dissipation trade-off: `⟨J⟩² / Var(J) ≤ Σ / 2` whenever `Var(J) > 0`. -/
theorem tur_precision_bound (s : TURState) (h_vpos : 0 < s.variance) :
    s.meanCurrent ^ 2 / s.variance ≤ s.entropyProd / 2 := by
  rw [div_le_div_iff₀ h_vpos (by norm_num)]
  linarith [s.h_tur]

/-- Zero entropy production (`Σ = 0`) forces zero net current under the TUR inequality. -/
theorem tur_zero_entropy_implies_zero_current (J var : ℝ)
    (h_tur : 2 * J ^ 2 ≤ var * 0) :
    J = 0 := by
  rw [mul_zero] at h_tur
  have hsq : J ^ 2 = 0 := by nlinarith [sq_nonneg J]
  exact sq_eq_zero_iff.mp hsq

/-- Any non-zero thermodynamic current requires strictly positive variance. -/
theorem tur_variance_lower_bound (s : TURState) (hJ : s.meanCurrent ≠ 0) :
    0 < s.variance := by
  by_contra h_le
  have hv0 : s.variance = 0 := le_antisymm (not_lt.mp h_le) s.h_var
  have h_tur := s.h_tur
  rw [hv0, zero_mul] at h_tur
  have hsq : s.meanCurrent ^ 2 = 0 := by nlinarith [sq_nonneg s.meanCurrent]
  exact hJ (sq_eq_zero_iff.mp hsq)

end Stratum.Universal.ThermodynamicUncertaintyInvariants
