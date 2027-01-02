import Mathlib

/-!
  # Formal Verification of DerivedMotivicHodgeTateInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Mixed Hodge-Tate motives: weight-graded pure summands `ℚ(-n)`,
  diagonal Hodge condition `p = q`, and Frobenius eigenvalue `q^n` norms.
-/

namespace Stratum.Universal.DerivedMotivicHodgeTateInvariants

/-- A Hodge-Tate weight-graded piece of Tate twist `n` (pure weight `2n`, `(p, q) = (n, n)`). -/
structure HodgeTatePiece where
  tateTwist : ℤ
  multiplicity : ℕ

/-- Hodge weight `2 * n` of a Hodge-Tate summand `ℚ(-n)^⊕m`. -/
def hodgeWeight (ht : HodgeTatePiece) : ℤ :=
  2 * ht.tateTwist

/-- Frobenius eigenvalue magnitude `q ^ n` for prime power `q > 1`. -/
noncomputable def frobeniusScale (q : ℝ) (n : ℤ) : ℝ :=
  q ^ n

theorem hodgeWeight_even (ht : HodgeTatePiece) :
    2 ∣ hodgeWeight ht :=
  dvd_mul_right 2 _

theorem frobeniusScale_pos {q : ℝ} (hq : 0 < q) (n : ℤ) :
    0 < frobeniusScale q n :=
  zpow_pos hq n

theorem frobeniusScale_monotone {q : ℝ} (hq : 1 ≤ q) {n m : ℤ} (hnm : n ≤ m) :
    frobeniusScale q n ≤ frobeniusScale q m := by
  unfold frobeniusScale
  exact zpow_le_zpow_right₀ hq hnm

theorem frobeniusScale_tensor (q : ℝ) (hq : q ≠ 0) (n m : ℤ) :
    frobeniusScale q (n + m) = frobeniusScale q n * frobeniusScale q m := by
  unfold frobeniusScale
  exact zpow_add₀ hq n m

end Stratum.Universal.DerivedMotivicHodgeTateInvariants
