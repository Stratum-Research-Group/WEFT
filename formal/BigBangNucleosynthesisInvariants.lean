import Mathlib

/-!
  # Formal Verification of BigBangNucleosynthesisInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Primordial neutron-to-proton freeze-out ratio `n/p = exp(-Δm / T_f)`
  and Big Bang Nucleosynthesis Helium-4 mass fraction `Y_p = 2(n/p)/(1 + n/p)`.
-/

namespace Stratum.Universal.BigBangNucleosynthesisInvariants

/-- Freeze-out neutron-to-proton ratio `n/p = exp(-deltaM / T_f)`. -/
noncomputable def npRatio (deltaM T_f : ℝ) : ℝ :=
  Real.exp (-deltaM / T_f)

/-- Primordial Helium-4 mass fraction `Y_p = 2 * r / (1 + r)` for `r = n/p`. -/
noncomputable def helium4MassFraction (r : ℝ) : ℝ :=
  2 * r / (1 + r)

theorem npRatio_pos (deltaM T_f : ℝ) :
    0 < npRatio deltaM T_f := by
  unfold npRatio
  exact Real.exp_pos _

theorem npRatio_lt_one {deltaM T_f : ℝ} (hdm : 0 < deltaM) (hT : 0 < T_f) :
    npRatio deltaM T_f < 1 := by
  unfold npRatio
  rw [Real.exp_lt_one_iff]
  exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hdm) hT

theorem helium4MassFraction_nonneg {r : ℝ} (hr : 0 ≤ r) :
    0 ≤ helium4MassFraction r := by
  unfold helium4MassFraction
  exact div_nonneg (by linarith) (by linarith)

theorem helium4MassFraction_lt_one {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) :
    helium4MassFraction r < 1 := by
  unfold helium4MassFraction
  rw [div_lt_one (by linarith)]
  linarith

end Stratum.Universal.BigBangNucleosynthesisInvariants
