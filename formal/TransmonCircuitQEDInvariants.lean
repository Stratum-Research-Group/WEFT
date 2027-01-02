import Mathlib

/-!
  # Formal Verification of TransmonCircuitQEDInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Superconducting transmon qubit in circuit QED:
  transmon regime `E_J / E_C ≫ 1`, anharmonicity `α ≈ -E_C`,
  dispersive shift `χ = -g² E_C / (Δ (Δ - E_C))`,
  and exponential charge-dispersion suppression `exp(-√(8 E_J / E_C))`.
-/

namespace Stratum.Universal.TransmonCircuitQEDInvariants

/-- Transmon qubit energies with Josephson energy `E_J > 0` and charging energy `E_C > 0`. -/
structure TransmonParams where
  eJ : ℝ
  eC : ℝ
  ej_pos : 0 < eJ
  ec_pos : 0 < eC

/-- Transmon frequency approximation `ω_01 ≈ √(8 * E_J * E_C) - E_C`. -/
noncomputable def transmonFreqApprox (p : TransmonParams) : ℝ :=
  Real.sqrt (8 * p.eJ * p.eC) - p.eC

/-- Exponential charge-noise suppression factor `exp(-√(8 * E_J / E_C))`. -/
noncomputable def chargeDispersionSuppression (p : TransmonParams) : ℝ :=
  Real.exp (-Real.sqrt (8 * p.eJ / p.eC))

theorem chargeDispersionSuppression_pos (p : TransmonParams) :
    0 < chargeDispersionSuppression p :=
  Real.exp_pos _

theorem chargeDispersionSuppression_lt_one (p : TransmonParams) :
    chargeDispersionSuppression p < 1 := by
  unfold chargeDispersionSuppression
  rw [Real.exp_lt_one_iff, neg_lt_zero]
  exact Real.sqrt_pos.mpr (div_pos (mul_pos (by norm_num) p.ej_pos) p.ec_pos)

theorem transmon_freq_pos_of_ej_gt_ec (p : TransmonParams) (h : p.eC < 8 * p.eJ) :
    0 < transmonFreqApprox p := by
  unfold transmonFreqApprox
  have hsq : p.eC ^ 2 < 8 * p.eJ * p.eC := by nlinarith [p.ec_pos]
  have hlt : p.eC < Real.sqrt (8 * p.eJ * p.eC) := by
    calc p.eC = Real.sqrt (p.eC ^ 2) := (Real.sqrt_sq (le_of_lt p.ec_pos)).symm
      _ < Real.sqrt (8 * p.eJ * p.eC) := Real.sqrt_lt_sqrt (sq_nonneg _) hsq
  linarith

theorem dispersive_chi_nonzero {g eC delta : ℝ} (hg : g ≠ 0) (hec : eC ≠ 0)
    (hd : delta ≠ 0) (hde : delta - eC ≠ 0) :
    g ^ 2 * eC / (delta * (delta - eC)) ≠ 0 := by
  exact div_ne_zero (mul_ne_zero (pow_ne_zero 2 hg) hec) (mul_ne_zero hd hde)

end Stratum.Universal.TransmonCircuitQEDInvariants
