import Mathlib

/-!
  # Formal Verification of StriatalD1D2PlasticityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Opposing dopaminergic plasticity on D1 vs. D2 striatal medium spiny neurons:
  dopamine burst (`δ > 0`) induces LTP on D1 (Gs/olf) and LTD on D2 (Gi/o),
  while dopamine dip (`δ < 0`) induces LTD on D1 and LTP on D2.
-/

namespace Stratum.Universal.StriatalD1D2PlasticityInvariants

/-- Dopamine-modulated D1 and D2 corticostriatal weight updates. -/
def d1WeightUpdate (w1 lr rpe pre : ℝ) : ℝ :=
  w1 + lr * rpe * pre

def d2WeightUpdate (w2 lr rpe pre : ℝ) : ℝ :=
  w2 - lr * rpe * pre

theorem dopamine_burst_opposes_d1_d2 {w1 w2 lr rpe pre : ℝ}
    (hlr : 0 < lr) (hrpe : 0 < rpe) (hpre : 0 < pre) :
    w1 < d1WeightUpdate w1 lr rpe pre ∧ d2WeightUpdate w2 lr rpe pre < w2 := by
  unfold d1WeightUpdate d2WeightUpdate
  have hpos : 0 < lr * rpe * pre := mul_pos (mul_pos hlr hrpe) hpre
  exact ⟨by linarith, by linarith⟩

theorem dopamine_dip_reverses_d1_d2 {w1 w2 lr rpe pre : ℝ}
    (hlr : 0 < lr) (hrpe : rpe < 0) (hpre : 0 < pre) :
    d1WeightUpdate w1 lr rpe pre < w1 ∧ w2 < d2WeightUpdate w2 lr rpe pre := by
  unfold d1WeightUpdate d2WeightUpdate
  have hneg : lr * rpe * pre < 0 := mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hlr hrpe) hpre
  exact ⟨by linarith, by linarith⟩

theorem zero_rpe_preserves_weights (w1 w2 lr pre : ℝ) :
    d1WeightUpdate w1 lr 0 pre = w1 ∧ d2WeightUpdate w2 lr 0 pre = w2 := by
  unfold d1WeightUpdate d2WeightUpdate
  constructor <;> ring

theorem d1_plus_d2_sum_invariant (w1 w2 lr rpe pre : ℝ) :
    d1WeightUpdate w1 lr rpe pre + d2WeightUpdate w2 lr rpe pre = w1 + w2 := by
  unfold d1WeightUpdate d2WeightUpdate
  ring

end Stratum.Universal.StriatalD1D2PlasticityInvariants
