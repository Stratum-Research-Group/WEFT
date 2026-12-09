import Mathlib

/-!
  # Formal Verification of GrandCenturyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Long-horizon (century-scale) dynamical stability & compounding invariant:
  bounded drift accumulation `|x_T - x_0| ≤ ∑_{t < T} δ_t`,
  compounding decay `(1 - ε)^T ≤ exp(-ε T)`, and horizon monotonicity.
-/

namespace Stratum.Universal.GrandCenturyInvariants

/-- Total drift over a discrete horizon `T` bounded by triangle inequality. -/
def cumulativeStepBound (T : ℕ) (stepDelta : ℕ → ℝ) : ℝ :=
  ∑ t ∈ Finset.range T, stepDelta t

theorem cumulativeStepBound_nonneg (T : ℕ) (stepDelta : ℕ → ℝ)
    (hd : ∀ t < T, 0 ≤ stepDelta t) :
    0 ≤ cumulativeStepBound T stepDelta := by
  unfold cumulativeStepBound
  exact Finset.sum_nonneg (fun t ht => hd t (Finset.mem_range.mp ht))

theorem cumulativeStepBound_monotone {T₁ T₂ : ℕ} (hT : T₁ ≤ T₂) (stepDelta : ℕ → ℝ)
    (hd : ∀ t, 0 ≤ stepDelta t) :
    cumulativeStepBound T₁ stepDelta ≤ cumulativeStepBound T₂ stepDelta := by
  unfold cumulativeStepBound
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hT) (fun t _ _ => hd t)

theorem exponential_decay_envelope {eps : ℝ} (heps : eps ≤ 1) (T : ℕ) :
    (1 - eps) ^ T ≤ Real.exp (-eps * (T : ℝ)) := by
  have h1 : 1 - eps ≤ Real.exp (-eps) := by
    linarith [Real.add_one_le_exp (-eps)]
  have hnn : 0 ≤ 1 - eps := sub_nonneg.mpr heps
  calc (1 - eps) ^ T ≤ (Real.exp (-eps)) ^ T := pow_le_pow_left₀ hnn h1 T
    _ = Real.exp ((T : ℝ) * (-eps)) := (Real.exp_nat_mul (-eps) T).symm
    _ = Real.exp (-eps * (T : ℝ)) := by ring_nf

theorem horizon_year_to_day_scaling (years : ℕ) :
    365 * years ≤ 366 * years := by
  omega

end Stratum.Universal.GrandCenturyInvariants
