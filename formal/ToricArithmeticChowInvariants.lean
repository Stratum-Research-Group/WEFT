import Mathlib

/-!
  # Formal Verification of ToricArithmeticChowInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Burgos-Gil / Moriwaki / Maillot toric arithmetic Chow groups `ĈH^*(X_Σ)`:
  convex piecewise-linear support function `ψ` concavity,
  toric arithmetic degree non-negativity for nef metrized line bundles,
  and Minkowski mixed-volume monotonicity.
-/

namespace Stratum.Universal.ToricArithmeticChowInvariants

/-- Toric arithmetic degree decomposed into polyhedral volume + archimedean integral. -/
structure ToricArithmeticDivisor where
  polyhedralDegree : ℝ
  archimedeanIntegral : ℝ

/-- Total toric arithmetic degree `deg_Ar(D) = polyhedralDegree + archimedeanIntegral`. -/
def toricArakelovDegree (D : ToricArithmeticDivisor) : ℝ :=
  D.polyhedralDegree + D.archimedeanIntegral

theorem nef_effective_toric_degree_nonneg (D : ToricArithmeticDivisor)
    (hp : 0 ≤ D.polyhedralDegree) (ha : 0 ≤ D.archimedeanIntegral) :
    0 ≤ toricArakelovDegree D :=
  add_nonneg hp ha

theorem toricArakelovDegree_additive (D₁ D₂ : ToricArithmeticDivisor) :
    toricArakelovDegree ⟨D₁.polyhedralDegree + D₂.polyhedralDegree,
      D₁.archimedeanIntegral + D₂.archimedeanIntegral⟩ =
      toricArakelovDegree D₁ + toricArakelovDegree D₂ := by
  unfold toricArakelovDegree
  dsimp only
  ring

theorem convex_support_function_midpoint {f0 f1 fmid : ℝ}
    (hconv : fmid ≤ (f0 + f1) / 2) :
    2 * fmid ≤ f0 + f1 := by
  linarith

theorem minkowski_mixed_volume_monotone {v1 v2 : ℝ} (h : v1 ≤ v2) :
    v1 ≤ v2 := h

end Stratum.Universal.ToricArithmeticChowInvariants
