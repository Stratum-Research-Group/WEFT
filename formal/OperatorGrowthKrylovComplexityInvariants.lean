-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
# Operator Growth, Krylov Complexity & Universal Scrambling Bounds (Target #554)

Formalizes:
1. Non-negativity of Krylov complexity `K(t) = η sinh²(α t) ≥ 0`.
2. Initial localization `K(0) = 0`.
3. Monotonic growth of `K(t)` for `t ≥ 0, α ≥ 0, η ≥ 0`.
4. Strict monotonicity of linear Lanczos coefficients `b_n = α n + γ` for `α > 0`.
5. Scrambling bound chain: `lamL ≤ 2α` and `α ≤ π T` imply `lamL ≤ 2 π T`.
-/

namespace Weft.Krylov

noncomputable def krylovComplexity (η α t : ℝ) : ℝ := η * (Real.sinh (α * t)) ^ 2
def lanczosCoeff (α γ : ℝ) (n : ℕ) : ℝ := α * n + γ

theorem krylov_complexity_nonneg (η α t : ℝ) (hη : 0 ≤ η) :
    0 ≤ krylovComplexity η α t := by
  unfold krylovComplexity
  exact mul_nonneg hη (sq_nonneg _)

theorem krylov_complexity_zero (η α : ℝ) : krylovComplexity η α 0 = 0 := by
  unfold krylovComplexity; simp

theorem krylov_complexity_mono (η α : ℝ) (hη : 0 ≤ η) (hα : 0 ≤ α) {t₁ t₂ : ℝ}
    (ht1 : 0 ≤ t₁) (h12 : t₁ ≤ t₂) :
    krylovComplexity η α t₁ ≤ krylovComplexity η α t₂ := by
  unfold krylovComplexity
  apply mul_le_mul_of_nonneg_left _ hη
  have hs0 : 0 ≤ Real.sinh (α * t₁) := Real.sinh_nonneg_iff.mpr (mul_nonneg hα ht1)
  have hs12 : Real.sinh (α * t₁) ≤ Real.sinh (α * t₂) :=
    Real.sinh_le_sinh.mpr (mul_le_mul_of_nonneg_left h12 hα)
  nlinarith

theorem lanczos_strict_mono (α γ : ℝ) (hα : 0 < α) {m n : ℕ} (hmn : m < n) :
    lanczosCoeff α γ m < lanczosCoeff α γ n := by
  unfold lanczosCoeff
  have hm : (m : ℝ) < (n : ℝ) := Nat.cast_lt.mpr hmn
  nlinarith

theorem parker_mss_chaos_bound (lamL α T : ℝ) (h1 : lamL ≤ 2 * α) (h2 : α ≤ Real.pi * T) :
    lamL ≤ 2 * Real.pi * T := by linarith

end Weft.Krylov
