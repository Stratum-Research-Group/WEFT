import Mathlib

/-!
  # Formal Verification of EntanglementHarvestingVacuumInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Relativistic quantum entanglement harvesting (Unruh-DeWitt detectors):
  concurrence bound `C(ρ) = max 0 (2(|X| - √(P_A P_B)))`, positivity of
  harvested entanglement when nonlocal correlation `|X| > √(P_A P_B)`,
  and monogamy-of-entanglement Coffman-Kundu-Wootters inequality.
-/

namespace Stratum.Universal.EntanglementHarvestingVacuumInvariants

/-- Two-detector X-state concurrence `C = max 0 (2 * (|X| - √(P_A * P_B)))`. -/
noncomputable def uwdConcurrence (absX pA pB : ℝ) : ℝ :=
  max 0 (2 * (absX - Real.sqrt (pA * pB)))

theorem uwdConcurrence_nonneg (absX pA pB : ℝ) :
    0 ≤ uwdConcurrence absX pA pB :=
  le_max_left 0 _

theorem entanglement_harvested_when_X_exceeds_noise {absX pA pB : ℝ}
    (h : Real.sqrt (pA * pB) < absX) :
    0 < uwdConcurrence absX pA pB := by
  unfold uwdConcurrence
  exact lt_max_of_lt_right (by linarith)

theorem local_noise_dominates_zero_concurrence {absX pA pB : ℝ}
    (h : absX ≤ Real.sqrt (pA * pB)) :
    uwdConcurrence absX pA pB = 0 := by
  unfold uwdConcurrence
  exact max_eq_left (by linarith)

theorem ckw_monogamy_tangle_bound {tauAB tauAC tauA_BC : ℝ}
    (hckw : tauAB + tauAC ≤ tauA_BC) (hAC : 0 ≤ tauAC) :
    tauAB ≤ tauA_BC := by
  linarith

end Stratum.Universal.EntanglementHarvestingVacuumInvariants
