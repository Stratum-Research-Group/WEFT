import Mathlib

/-!
  # Formal Verification of PAdicUltrametricInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of `p`-adic ultrametric invariants via Mathlib's
  `padicNorm`: non-negativity, multiplicativity, the strong ultrametric
  triangle inequality `|x + y|_p ≤ max |x|_p |y|_p`, and the isosceles
  triangle property when `|x|_p ≠ |y|_p`.
-/

namespace Stratum.Universal.PAdicUltrametricInvariants

/-- Non-negativity of the `p`-adic norm on `ℚ`. -/
theorem padic_nonneg (p : ℕ) (x : ℚ) :
    0 ≤ padicNorm p x :=
  padicNorm.nonneg x

/-- Multiplicativity of the `p`-adic norm on `ℚ`. -/
theorem padic_multiplicative (p : ℕ) [Fact p.Prime] (x y : ℚ) :
    padicNorm p (x * y) = padicNorm p x * padicNorm p y :=
  padicNorm.mul x y

/-- Strong ultrametric triangle inequality: `|x + y|_p ≤ max |x|_p |y|_p`. -/
theorem padic_ultrametric_triangle (p : ℕ) [Fact p.Prime] (x y : ℚ) :
    padicNorm p (x + y) ≤ max (padicNorm p x) (padicNorm p y) :=
  padicNorm.nonarchimedean

/-- Ultrametric isosceles principle: if `|x|_p ≠ |y|_p`, then `|x + y|_p = max |x|_p |y|_p`. -/
theorem padic_isosceles (p : ℕ) [Fact p.Prime] {x y : ℚ}
    (hne : padicNorm p x ≠ padicNorm p y) :
    padicNorm p (x + y) = max (padicNorm p x) (padicNorm p y) :=
  padicNorm.add_eq_max_of_ne hne

end Stratum.Universal.PAdicUltrametricInvariants
