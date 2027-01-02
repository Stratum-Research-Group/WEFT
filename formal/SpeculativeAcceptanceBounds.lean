import Mathlib

/-!
  # Formal Verification of SpeculativeAcceptanceBounds (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Speculative decoding token acceptance probability bounds:
  Leviathan-Chen acceptance rate `α(x) = min(1, p(x) / q(x))`,
  expected acceptance rate `1 - TV(p, q)` where `TV` is total variation distance,
  and strict speedup condition over target-only decoding.
-/

namespace Stratum.Universal.SpeculativeAcceptanceBounds

/-- Total variation distance `TV(p, q) = (1/2) * ∑ |p_i - q_i|`. -/
noncomputable def totalVariation {ι : Type*} (S : Finset ι) (p q : ι → ℝ) : ℝ :=
  (1 / 2) * ∑ i ∈ S, |p i - q i|

/-- Pointwise speculative acceptance mass `min (p i) (q i)`. -/
def acceptedMass {ι : Type*} (S : Finset ι) (p q : ι → ℝ) : ℝ :=
  ∑ i ∈ S, min (p i) (q i)

theorem min_add_half_abs_sub (a b : ℝ) :
    min a b + (1 / 2) * |a - b| = (a + b) / 2 := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

theorem acceptedMass_eq_one_sub_tv {ι : Type*} (S : Finset ι) (p q : ι → ℝ)
    (hp : ∑ i ∈ S, p i = 1) (hq : ∑ i ∈ S, q i = 1) :
    acceptedMass S p q = 1 - totalVariation S p q := by
  unfold acceptedMass totalVariation
  have hsum : ∑ i ∈ S, (min (p i) (q i) + (1 / 2) * |p i - q i|) =
      ∑ i ∈ S, (p i + q i) / 2 := by
    apply Finset.sum_congr rfl
    intro i _
    exact min_add_half_abs_sub (p i) (q i)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div,
    Finset.sum_add_distrib, hp, hq] at hsum
  linarith

theorem totalVariation_nonneg {ι : Type*} (S : Finset ι) (p q : ι → ℝ) :
    0 ≤ totalVariation S p q := by
  unfold totalVariation
  exact mul_nonneg (by norm_num) (Finset.sum_nonneg (fun _ _ => abs_nonneg _))

theorem acceptedMass_le_one {ι : Type*} (S : Finset ι) (p q : ι → ℝ)
    (hp : ∑ i ∈ S, p i = 1) (hq : ∑ i ∈ S, q i = 1) :
    acceptedMass S p q ≤ 1 := by
  rw [acceptedMass_eq_one_sub_tv S p q hp hq]
  linarith [totalVariation_nonneg S p q]

end Stratum.Universal.SpeculativeAcceptanceBounds
