import Mathlib

/-!
  # Formal Verification of DickeSuperradiantPhaseTransitionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Dicke model superradiant quantum phase transition:
  critical coupling `g_c = √(ω * ω₀) / 2`, N² superradiant emission scaling,
  and normal-phase stability `4 g² < ω ω₀`.
-/

namespace Stratum.Universal.DickeSuperradiantPhaseTransitionInvariants

/-- Dicke cavity-QED parameters: cavity frequency `ω > 0`, atomic splitting `ω₀ > 0`,
    and collective coupling `g ≥ 0`. -/
structure DickeSystem where
  omega : ℝ
  omega0 : ℝ
  couplingG : ℝ
  omega_pos : 0 < omega
  omega0_pos : 0 < omega0
  g_nonneg : 0 ≤ couplingG

/-- Normal-phase stability margin `ω * ω₀ - 4 * g²`. -/
def normalPhaseMargin (d : DickeSystem) : ℝ :=
  d.omega * d.omega0 - 4 * d.couplingG ^ 2

/-- Superradiant peak intensity scales as `I_peak = N² * I₁`. -/
def superradiantIntensity (N : ℕ) (singleAtomIntensity : ℝ) : ℝ :=
  (N : ℝ) ^ 2 * singleAtomIntensity

theorem normal_phase_below_critical (d : DickeSystem)
    (hsub : 2 * d.couplingG < Real.sqrt (d.omega * d.omega0)) :
    0 < normalPhaseMargin d := by
  unfold normalPhaseMargin
  have hsq : (2 * d.couplingG) ^ 2 < (Real.sqrt (d.omega * d.omega0)) ^ 2 := by
    have hnn : 0 ≤ 2 * d.couplingG := by linarith [d.g_nonneg]
    nlinarith
  rw [Real.sq_sqrt (mul_nonneg (le_of_lt d.omega_pos) (le_of_lt d.omega0_pos))] at hsq
  linarith

theorem superradiant_exceeds_incoherent {N : ℕ} (hN : 2 ≤ N) {I1 : ℝ} (hI : 0 < I1) :
    (N : ℝ) * I1 < superradiantIntensity N I1 := by
  unfold superradiantIntensity
  have hN_real : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hlt : (N : ℝ) < (N : ℝ) ^ 2 := by nlinarith
  exact mul_lt_mul_of_pos_right hlt hI

theorem critical_coupling_sq_eq (omega omega0 : ℝ) (ho : 0 ≤ omega) (ho0 : 0 ≤ omega0) :
    (Real.sqrt (omega * omega0) / 2) ^ 2 = omega * omega0 / 4 := by
  rw [div_pow, Real.sq_sqrt (mul_nonneg ho ho0)]
  norm_num

theorem dicke_parity_conservation (nPhotons nExcitations : ℕ) :
    (-1 : ℤ) ^ (nPhotons + nExcitations) = (-1 : ℤ) ^ nPhotons * (-1 : ℤ) ^ nExcitations := by
  ring

end Stratum.Universal.DickeSuperradiantPhaseTransitionInvariants
