import Mathlib

/-!
  # Formal Verification of MotivicAbelianVarietiesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motives of Abelian varieties: Chow-Künneth decomposition `h(A) = ⊕_{i=0}^{2g} h^i(A)`
  with `h^i(A) = ⋀^i h^1(A)`, Betti numbers `b_i = C(2g, i)`,
  and Euler characteristic `χ(A) = (1 - 1)^{2g} = 0` for `g ≥ 1`.
-/

namespace Stratum.Universal.MotivicAbelianVarietiesInvariants

/-- Betti number `b_i(A) = Nat.choose (2 * g) i` of a `g`-dimensional Abelian variety. -/
def abelianBetti (g i : ℕ) : ℕ :=
  Nat.choose (2 * g) i

theorem abelianBetti_total_sum (g : ℕ) :
    ∑ i ∈ Finset.range (2 * g + 1), abelianBetti g i = 2 ^ (2 * g) := by
  unfold abelianBetti
  exact Nat.sum_range_choose (2 * g)

theorem abelianBetti_poincare_duality {g i : ℕ} (hi : i ≤ 2 * g) :
    abelianBetti g (2 * g - i) = abelianBetti g i := by
  unfold abelianBetti
  exact Nat.choose_symm hi

theorem abelian_variety_euler_char_zero {g : ℕ} (hg : 1 ≤ g) :
    ∑ i ∈ Finset.range (2 * g + 1), (-1 : ℤ) ^ i * (abelianBetti g i : ℤ) = 0 := by
  unfold abelianBetti
  have hne : 2 * g ≠ 0 := by omega
  have h := Int.alternating_sum_range_choose_of_ne hne
  simpa [mul_comm] using h

theorem h1_abelian_rank_even (g : ℕ) :
    abelianBetti g 1 = 2 * g := by
  unfold abelianBetti
  exact Nat.choose_one_right (2 * g)

end Stratum.Universal.MotivicAbelianVarietiesInvariants
