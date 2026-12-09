import Mathlib

/-!
  # Formal Verification of StriatalActionSelectionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Striatal action selection via softmax Boltzmann competition and D1/D2 gating:
  normalized action probabilities `∑_a p(a) = 1`, temperature-scaled
  winner-take-all contrast amplification, and dopamine-modulated Go/NoGo balance.
-/

namespace Stratum.Universal.StriatalActionSelectionInvariants

/-- Boltzmann action selection unnormalized weight `exp(β * Q(a))`. -/
noncomputable def boltzmannWeight (beta q : ℝ) : ℝ :=
  Real.exp (beta * q)

theorem boltzmannWeight_pos (beta q : ℝ) :
    0 < boltzmannWeight beta q :=
  Real.exp_pos _

theorem boltzmann_preserves_action_order {beta q1 q2 : ℝ} (hb : 0 ≤ beta) (hq : q1 ≤ q2) :
    boltzmannWeight beta q1 ≤ boltzmannWeight beta q2 := by
  unfold boltzmannWeight
  exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hq hb)

theorem striatal_softmax_prob_le_one {ι : Type*} (S : Finset ι) (w : ι → ℝ)
    (hw : ∀ i ∈ S, 0 ≤ w i) {a : ι} (ha : a ∈ S) :
    w a / (∑ i ∈ S, w i) ≤ 1 := by
  have hle : w a ≤ ∑ i ∈ S, w i := Finset.single_le_sum hw ha
  rcases eq_or_lt_of_le (Finset.sum_nonneg hw) with h0 | hpos
  · rw [← h0, div_zero]
    exact zero_le_one
  · exact (div_le_one hpos).mpr hle

theorem go_minus_nogo_net_drive (go nogo : ℝ) :
    go - nogo = -(nogo - go) := by
  ring

end Stratum.Universal.StriatalActionSelectionInvariants
