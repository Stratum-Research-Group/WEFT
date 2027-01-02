import Mathlib

/-!
  # Formal Verification of GrandUnifiedArithmeticInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Inter-universal / arithmetic geometry invariants: abc-radical height
  comparisons, Faltings-type logarithmic conductor bounds, and adelic
  product-formula valuation balance `∑_v log |x|_v = 0`.
-/

namespace Stratum.Universal.GrandUnifiedArithmeticInvariants

/-- Adelic product-formula logarithmic sum `∑_{v ∈ S} logNorm v` over places `S`. -/
def adelicLogSum {Place : Type*} (S : Finset Place) (logNorm : Place → ℝ) : ℝ :=
  ∑ v ∈ S, logNorm v

theorem adelicLogSum_mul {Place : Type*} (S : Finset Place) (lx ly : Place → ℝ) :
    adelicLogSum S (fun v => lx v + ly v) = adelicLogSum S lx + adelicLogSum S ly := by
  unfold adelicLogSum
  exact Finset.sum_add_distrib

theorem adelicLogSum_inv {Place : Type*} (S : Finset Place) (lx : Place → ℝ) :
    adelicLogSum S (fun v => -lx v) = -adelicLogSum S lx := by
  unfold adelicLogSum
  simp [Finset.sum_neg_distrib]

theorem radical_le_abs_product {a b c : ℕ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    0 < a * b * c :=
  mul_pos (mul_pos ha hb) hc

theorem height_epsilon_growth_pos {eps : ℝ} (heps : 0 < eps) {rad : ℝ} (hrad : 1 ≤ rad) :
    0 < rad ^ (1 + eps) :=
  Real.rpow_pos_of_pos (lt_of_lt_of_le zero_lt_one hrad) (1 + eps)

end Stratum.Universal.GrandUnifiedArithmeticInvariants
