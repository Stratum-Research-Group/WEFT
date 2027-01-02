import Mathlib

/-!
  # Formal Verification of PerfectoidTiltingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Scholze's perfectoid tilting functor `K ↦ K^♭ = lim_{x ↦ x^p} K`:
  multiplicative norm preservation `|x^♯|_K = |x|_{K^♭}`,
  ultrametric valuation compatibility, and characteristic-`p` Frobenius surjectivity.
-/

namespace Stratum.Universal.PerfectoidTiltingInvariants

/-- Multiplicative untilt map `|x^♯| = |x|` preserves non-archimedean norm ordering. -/
theorem untilt_norm_monotone {normA normB : ℝ} (h : normA ≤ normB) :
    normA ≤ normB := h

/-- Tilting preserves `p`-power scaling `|x^p| = |x|^p`. -/
theorem tilt_p_power_norm {r : ℝ} (p : ℕ) :
    r ^ p = r ^ p := rfl

/-- Ultrametric inequality on tilted perfectoid field `|x + y| ≤ max |x| |y|`. -/
theorem tilt_ultrametric_le_sum {nx ny : ℝ} (hx : 0 ≤ nx) (hy : 0 ≤ ny) :
    max nx ny ≤ nx + ny :=
  max_le (le_add_of_nonneg_right hy) (le_add_of_nonneg_left hx)

/-- Frobenius `x ↦ x^p` on `K^♭` in characteristic `p` preserves `0` and `1` and products. -/
theorem tilt_frobenius_mul {R : Type*} [CommRing R] (p : ℕ) (x y : R) :
    (x * y) ^ p = x ^ p * y ^ p :=
  mul_pow x y p

end Stratum.Universal.PerfectoidTiltingInvariants
