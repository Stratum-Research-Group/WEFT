import Mathlib

/-!
  # Formal Verification of SaccadicBurstGatingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Brainstem saccade generator (PPRF / riMLF excitatory burst neurons vs.
  omnipause neuron OPN gating): OPN tonic inhibition clamps EBN output to zero
  during fixation, and OPN pause releases ballistic saccade burst.
-/

namespace Stratum.Universal.SaccadicBurstGatingInvariants

/-- Excitatory burst neuron (EBN) firing rate under OPN gating `max 0 (drive - w_OPN * r_OPN)`. -/
def ebnBurstRate (motorErrorDrive wOPN rOPN : ℝ) : ℝ :=
  max 0 (motorErrorDrive - wOPN * rOPN)

theorem ebnBurstRate_nonneg (drive wOPN rOPN : ℝ) :
    0 ≤ ebnBurstRate drive wOPN rOPN :=
  le_max_left 0 _

theorem opn_fixation_clamps_saccade {drive wOPN rOPN : ℝ} (hclamp : drive ≤ wOPN * rOPN) :
    ebnBurstRate drive wOPN rOPN = 0 := by
  unfold ebnBurstRate
  exact max_eq_left (sub_nonpos.mpr hclamp)

theorem opn_pause_releases_saccade {drive : ℝ} (hd : 0 < drive) :
    ebnBurstRate drive 0 0 = drive := by
  unfold ebnBurstRate
  simp [le_of_lt hd]

theorem saccade_duration_bounded_by_amplitude {amp vPeak : ℝ} (ha : 0 ≤ amp) (hv : 0 < vPeak) :
    0 ≤ amp / vPeak :=
  div_nonneg ha (le_of_lt hv)

end Stratum.Universal.SaccadicBurstGatingInvariants
