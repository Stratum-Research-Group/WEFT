import Mathlib

/-!
  # Formal Verification of STDPConvergenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Spike-Timing-Dependent Plasticity (STDP) asymmetric exponential window:
  LTP (`Δt > 0`: `A_+ exp(-Δt / τ_+)`), LTD (`Δt < 0`: `-A_- exp(Δt / τ_-)`),
  and soft-bounded synaptic weight homeostasis `w ∈ [0, w_max]`.
-/

namespace Stratum.Universal.STDPConvergenceInvariants

/-- Asymmetric STDP exponential plasticity kernel `Δw(Δt)`. -/
noncomputable def stdpWindow (aPlus aMinus tauPlus tauMinus dt : ℝ) : ℝ :=
  if 0 < dt then aPlus * Real.exp (-dt / tauPlus)
  else if dt < 0 then -aMinus * Real.exp (dt / tauMinus)
  else 0

theorem stdp_causal_ltp_pos {aPlus aMinus tauPlus tauMinus dt : ℝ}
    (ha : 0 < aPlus) (hdt : 0 < dt) :
    0 < stdpWindow aPlus aMinus tauPlus tauMinus dt := by
  unfold stdpWindow
  rw [if_pos hdt]
  exact mul_pos ha (Real.exp_pos _)

theorem stdp_anticausal_ltd_neg {aPlus aMinus tauPlus tauMinus dt : ℝ}
    (ha : 0 < aMinus) (hdt : dt < 0) :
    stdpWindow aPlus aMinus tauPlus tauMinus dt < 0 := by
  unfold stdpWindow
  rw [if_neg (not_lt.mpr (le_of_lt hdt)), if_pos hdt]
  have hexp : 0 < Real.exp (dt / tauMinus) := Real.exp_pos _
  nlinarith

theorem stdp_simultaneous_zero (aPlus aMinus tauPlus tauMinus : ℝ) :
    stdpWindow aPlus aMinus tauPlus tauMinus 0 = 0 := by
  unfold stdpWindow
  simp

theorem soft_bound_weight_clipped (w wMax : ℝ) (hmax : 0 ≤ wMax) :
    0 ≤ max 0 (min wMax w) ∧ max 0 (min wMax w) ≤ wMax :=
  ⟨le_max_left 0 _, max_le hmax (min_le_left _ _)⟩

end Stratum.Universal.STDPConvergenceInvariants
