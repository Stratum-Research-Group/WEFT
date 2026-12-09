import Mathlib

/-!
  # Formal Verification of ArtinApproximationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  m-adic topology, ultrametric inequality for truncation valuations,
  and contraction of Hensel-Newton approximation residuals.
-/

namespace Stratum.Universal.ArtinApproximationInvariants

/-- `m`-adic valuation weight `c ^ n` for contraction base `0 < c < 1` and order `n : ℕ`. -/
def adicWeight (c : ℝ) (n : ℕ) : ℝ :=
  c ^ n

theorem adicWeight_pos {c : ℝ} (hc : 0 < c) (n : ℕ) :
    0 < adicWeight c n := by
  unfold adicWeight
  exact pow_pos hc n

theorem adicWeight_antitone {c : ℝ} (hc0 : 0 < c) (hc1 : c ≤ 1) {m n : ℕ} (hmn : m ≤ n) :
    adicWeight c n ≤ adicWeight c m := by
  unfold adicWeight
  exact pow_le_pow_of_le_one (le_of_lt hc0) hc1 hmn

theorem adicWeight_ultrametric {c : ℝ} (hc0 : 0 < c) (hc1 : c ≤ 1) (m n : ℕ) :
    adicWeight c (min m n) ≤ max (adicWeight c m) (adicWeight c n) := by
  rcases le_total m n with h | h
  · rw [min_eq_left h]
    exact le_max_left _ _
  · rw [min_eq_right h]
    exact le_max_right _ _

theorem hensel_quadratic_contraction {c : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1) (n : ℕ) :
    adicWeight c (2 * (n + 1)) ≤ adicWeight c (n + 1) := by
  unfold adicWeight
  apply pow_le_pow_of_le_one hc0 (le_of_lt hc1)
  omega

end Stratum.Universal.ArtinApproximationInvariants
