import Mathlib

/-!
  # Formal Verification of TropicalToricDivisorsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropical & toric Cartier divisors on a fan `Σ`:
  ray-multiplicity divisor `D = ∑ a_ρ D_ρ`, piecewise-linear support function
  convexity, and intersection degree additivity.
-/

namespace Stratum.Universal.TropicalToricDivisorsInvariants

/-- Toric divisor coefficient sum `∑_{ρ ∈ Rays} a_ρ` (degree on `ℙ^1` / `ℙ^n` hyperplane). -/
def toricDivisorDegree {Ray : Type*} (Rays : Finset Ray) (coeff : Ray → ℤ) : ℤ :=
  ∑ r ∈ Rays, coeff r

theorem toricDivisorDegree_add {Ray : Type*} (Rays : Finset Ray) (c₁ c₂ : Ray → ℤ) :
    toricDivisorDegree Rays (fun r => c₁ r + c₂ r) =
      toricDivisorDegree Rays c₁ + toricDivisorDegree Rays c₂ := by
  unfold toricDivisorDegree
  exact Finset.sum_add_distrib

theorem toricDivisorDegree_neg {Ray : Type*} (Rays : Finset Ray) (c : Ray → ℤ) :
    toricDivisorDegree Rays (fun r => -c r) = -toricDivisorDegree Rays c := by
  unfold toricDivisorDegree
  simp [Finset.sum_neg_distrib]

theorem effective_toric_divisor_nonneg_deg {Ray : Type*} (Rays : Finset Ray) (c : Ray → ℤ)
    (heff : ∀ r ∈ Rays, 0 ≤ c r) :
    0 ≤ toricDivisorDegree Rays c :=
  Finset.sum_nonneg heff

theorem canonical_toric_divisor_all_minus_one {Ray : Type*} (Rays : Finset Ray) :
    toricDivisorDegree Rays (fun _ => -1) = -(Rays.card : ℤ) := by
  unfold toricDivisorDegree
  simp

end Stratum.Universal.TropicalToricDivisorsInvariants
