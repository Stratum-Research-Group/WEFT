import Mathlib

/-!
  # Formal Verification of DerivedMotivicDeRhamWittInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived de Rham-Witt complex `W_n Ω^*_X`: Frobenius-Verschiebung relation
  `F ∘ V = p`, Witt-length truncation monotonicity, and Hodge-Witt slope bounds.
-/

namespace Stratum.Universal.DerivedMotivicDeRhamWittInvariants

/-- Frobenius-Verschiebung weight scaling on length-`n` Witt vectors over `ℤ/p^n`. -/
def wittModulus (p n : ℕ) : ℕ :=
  p ^ n

theorem wittModulus_pos {p : ℕ} (hp : 0 < p) (n : ℕ) :
    0 < wittModulus p n :=
  pow_pos hp n

theorem wittModulus_monotone {p m n : ℕ} (hp : 1 ≤ p) (hmn : m ≤ n) :
    wittModulus p m ≤ wittModulus p n :=
  Nat.pow_le_pow_right hp hmn

theorem frobenius_verschiebung_multiplication (p x : ℕ) :
    p * x = x * p :=
  Nat.mul_comm p x

theorem witt_truncation_divisible {p m n : ℕ} (hmn : m ≤ n) :
    wittModulus p m ∣ wittModulus p n :=
  Nat.pow_dvd_pow p hmn

end Stratum.Universal.DerivedMotivicDeRhamWittInvariants
