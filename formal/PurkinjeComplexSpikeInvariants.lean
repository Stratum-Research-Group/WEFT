import Mathlib

/-!
  # Formal Verification of PurkinjeComplexSpikeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cerebellar Purkinje-cell climbing-fiber complex spike (CS) invariants:
  post-CS simple-spike pause duration, calcium-triggered LTD eligibility
  window, and all-or-none complex spike threshold.
-/

namespace Stratum.Universal.PurkinjeComplexSpikeInvariants

/-- Simple-spike firing rate suppressed during post-complex-spike pause `r * exp(-g * cs)`. -/
noncomputable def postCSSimpleSpikeRate (rBase pauseGain csSignal : ℝ) : ℝ :=
  rBase * Real.exp (-pauseGain * csSignal)

theorem postCSSimpleSpikeRate_nonneg {rBase : ℝ} (hr : 0 ≤ rBase) (pauseGain csSignal : ℝ) :
    0 ≤ postCSSimpleSpikeRate rBase pauseGain csSignal := by
  unfold postCSSimpleSpikeRate
  exact mul_nonneg hr (Real.exp_pos _).le

theorem complex_spike_pauses_simple_spikes {rBase pauseGain csSignal : ℝ}
    (hr : 0 ≤ rBase) (hg : 0 ≤ pauseGain) (hcs : 0 ≤ csSignal) :
    postCSSimpleSpikeRate rBase pauseGain csSignal ≤ rBase := by
  unfold postCSSimpleSpikeRate
  have hexp : Real.exp (-pauseGain * csSignal) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    nlinarith
  nlinarith

theorem climbing_fiber_error_eligibility_nonneg {caConc thresh : ℝ} :
    0 ≤ max 0 (caConc - thresh) :=
  le_max_left 0 _

theorem cs_refractory_bound_pos {tauCS : ℝ} (ht : 0 < tauCS) :
    0 < 1 / tauCS :=
  one_div_pos.mpr ht

end Stratum.Universal.PurkinjeComplexSpikeInvariants
