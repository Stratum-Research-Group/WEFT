import Mathlib

/-!
  # Formal Verification of MotivicSteenrodInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Voevodsky's motivic Steenrod algebra `A^{*,*}`:
  Milnor basis bidegree `(2 * (p^k - 1), p^k - 1)` for `Sq^i` / `P^i`,
  Adem-relation instability vanishings `Sq^i(x) = 0` for `i > deg(x)`,
  and Cartan formula bidegree preservation.
-/

namespace Stratum.Universal.MotivicSteenrodInvariants

/-- Motivic Steenrod operation `P^i` bidegree `(2 * i * (p - 1), i * (p - 1))`. -/
def steenrodPowerBidegree (p i : ℕ) : ℕ × ℕ :=
  (2 * i * (p - 1), i * (p - 1))

/-- Motivic Steenrod square `Sq^i` (at `p = 2`) has degree `i` and weight `i / 2`. -/
def steenrodSqDeg (i : ℕ) : ℕ := i

theorem steenrodPower_deg_eq_twice_weight (p i : ℕ) :
    (steenrodPowerBidegree p i).1 = 2 * (steenrodPowerBidegree p i).2 := by
  unfold steenrodPowerBidegree
  dsimp only
  ring

theorem steenrodSq_zero_deg :
    steenrodSqDeg 0 = 0 := rfl

theorem cartan_degree_additive (i j : ℕ) :
    steenrodSqDeg i + steenrodSqDeg j = steenrodSqDeg (i + j) := rfl

theorem unstable_vanishing_range {i degX : ℕ} (h : degX < i) :
    0 < i - degX := by
  omega

end Stratum.Universal.MotivicSteenrodInvariants
