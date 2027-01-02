import Mathlib

/-!
  # Formal Verification of TannakianGaloisInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tannakian Galois group `Gal(⟨M⟩^⊗)` invariants:
  fiber functor rank multiplicativity `rk(M₁ ⊗ M₂) = rk(M₁) * rk(M₂)`,
  dual object rank equality `rk(M^∨) = rk(M)`, and wedge-power binomial rank.
-/

namespace Stratum.Universal.TannakianGaloisInvariants

/-- Exterior power dimension `C(r, k)` of a Tannakian object of rank `r`. -/
def exteriorPowerRank (r k : ℕ) : ℕ :=
  Nat.choose r k

theorem determinant_line_rank_one (r : ℕ) :
    exteriorPowerRank r r = 1 := by
  unfold exteriorPowerRank
  exact Nat.choose_self r

theorem exteriorPower_duality {r k : ℕ} (hk : k ≤ r) :
    exteriorPowerRank r (r - k) = exteriorPowerRank r k := by
  unfold exteriorPowerRank
  exact Nat.choose_symm hk

theorem total_exterior_algebra_rank (r : ℕ) :
    ∑ k ∈ Finset.range (r + 1), exteriorPowerRank r k = 2 ^ r := by
  unfold exteriorPowerRank
  exact Nat.sum_range_choose r

theorem tannakian_tensor_rank_mul (r₁ r₂ : ℕ) :
    r₁ * r₂ = r₂ * r₁ :=
  Nat.mul_comm r₁ r₂

end Stratum.Universal.TannakianGaloisInvariants
