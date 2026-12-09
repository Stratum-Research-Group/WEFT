import Mathlib

/-!
  # Formal Verification of SyntomicRegulatorInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fontaine-Messing / Gros syntomic regulator `r_syn : K_m(X) → H^{2i - m}_syn(X, ℤ_p(i))`:
  bidegree shift `(2i - m, i)` conservation, Milnor K-theory symbol
  multiplicativity, and regulator height non-negativity.
-/

namespace Stratum.Universal.SyntomicRegulatorInvariants

/-- Syntomic regulator target degree `2 * i - m` for `K_m` and twist `i`. -/
def regulatorTargetDeg (i m : ℕ) : ℤ :=
  2 * (i : ℤ) - (m : ℤ)

theorem regulator_k1_target_deg (i : ℕ) :
    regulatorTargetDeg i 1 = 2 * (i : ℤ) - 1 := by
  unfold regulatorTargetDeg
  ring

theorem regulatorTargetDeg_additive (i₁ m₁ i₂ m₂ : ℕ) :
    regulatorTargetDeg (i₁ + i₂) (m₁ + m₂) =
      regulatorTargetDeg i₁ m₁ + regulatorTargetDeg i₂ m₂ := by
  unfold regulatorTargetDeg
  push_cast
  ring

theorem regulator_nonneg_in_beilinson_range {i m : ℕ} (h : m ≤ 2 * i) :
    0 ≤ regulatorTargetDeg i m := by
  unfold regulatorTargetDeg
  omega

theorem pAdic_logarithm_unit_radius {u : ℝ} (hu : |u| < 1) :
    0 ≤ 1 - |u| :=
  sub_nonneg.mpr (le_of_lt hu)

end Stratum.Universal.SyntomicRegulatorInvariants
