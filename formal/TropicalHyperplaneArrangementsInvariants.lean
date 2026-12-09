import Mathlib

/-!
  # Formal Verification of TropicalHyperplaneArrangementsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropical hyperplane arrangements & ReLU neural network linear regions:
  Zaslavsky's chamber count upper bound `∑_{k=0}^d C(m, k) ≤ 2^m`,
  tropical hyperplane bend locus `max_{i ≠ j} (a_i + x_i)`,
  and piecewise-linear convexity.
-/

namespace Stratum.Universal.TropicalHyperplaneArrangementsInvariants

/-- Zaslavsky's upper bound on regions of `m` hyperplanes in `ℝ^d`:
    `∑_{k=0}^d C(m, k) ≤ 2^m`. -/
theorem zaslavsky_regions_le_two_pow (m d : ℕ) :
    ∑ k ∈ Finset.range (min d m + 1), Nat.choose m k ≤ 2 ^ m := by
  calc ∑ k ∈ Finset.range (min d m + 1), Nat.choose m k
      ≤ ∑ k ∈ Finset.range (m + 1), Nat.choose m k :=
        Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_succ (min_le_right d m)))
    _ = 2 ^ m := Nat.sum_range_choose m

/-- Tropical linear form `sup'_{i ∈ S} (a_i + x_i)` is convex (subadditive in `λ`-mixtures). -/
theorem tropical_hyperplane_convex {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (a x y : ι → ℝ) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    S.sup' hS (fun i => a i + (t * x i + (1 - t) * y i)) ≤
      t * S.sup' hS (fun i => a i + x i) + (1 - t) * S.sup' hS (fun i => a i + y i) := by
  apply Finset.sup'_le
  intro i hi
  have hx := Finset.le_sup' (fun j => a j + x j) hi
  have hy := Finset.le_sup' (fun j => a j + y j) hi
  have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  nlinarith

theorem relu_arrangement_max_nonneg (x : ℝ) :
    0 ≤ max 0 x :=
  le_max_left 0 x

end Stratum.Universal.TropicalHyperplaneArrangementsInvariants
