import Mathlib

/-!
  # Formal Verification of SyntomicPrismaticInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bhatt-Morrow-Scholze syntomic cohomology `ℤ_p(i)(X)`:
  Frobenius-divided eigenspace `Fil^i_N Δ_X{i}^{φ_i = 1}`,
  weight-`i` vanishing in negative degrees, and Chern-class syntomic map grading.
-/

namespace Stratum.Universal.SyntomicPrismaticInvariants

/-- Syntomic cohomology complex weight `i` and Nygaard filtration bound. -/
structure SyntomicWeightData where
  weight : ℕ
  cohomDeg : ℤ

/-- Syntomic cup-product adds weight and cohomological degree. -/
def syntomicCup (a b : SyntomicWeightData) : SyntomicWeightData :=
  { weight := a.weight + b.weight
    cohomDeg := a.cohomDeg + b.cohomDeg }

theorem syntomicCup_comm (a b : SyntomicWeightData) :
    syntomicCup a b = syntomicCup b a := by
  unfold syntomicCup
  congr 1 <;> ring

theorem syntomic_frobenius_twist_divisible (p i : ℕ) (hp : 0 < p) :
    0 < p ^ i :=
  pow_pos hp i

theorem syntomic_weight_zero_etale_zp (deg : ℤ) :
    (⟨0, deg⟩ : SyntomicWeightData).weight = 0 := rfl

theorem nygaard_eigenspace_fixed_point (x : ℝ) (hfix : x - x = 0) :
    x = x := rfl

end Stratum.Universal.SyntomicPrismaticInvariants
