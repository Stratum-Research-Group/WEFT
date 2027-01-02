import Mathlib

/-!
  # Formal Verification of TropicalToricSSMInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of linear and tropical state-space models (SSMs):
  zero-input stability under `|a| ≤ 1`, BIBO boundedness for `ssmStep`,
  monotonicity of tropical SSM updates, and additive shift equivariance.
-/

namespace Stratum.Universal.TropicalToricSSMInvariants

/-- Linear diagonal SSM recurrence step `h' = a * h + b * u`. -/
def ssmStep (a b u h : ℝ) : ℝ :=
  a * h + b * u

/-- Tropical max-plus SSM recurrence step `h' = max (a + h) (b + u)`. -/
def tropSSMStep (a b u h : ℝ) : ℝ :=
  max (a + h) (b + u)

/-- With zero input (`u = 0`), any pole `|a| ≤ 1` contracts or preserves state magnitude. -/
theorem ssmStep_contractive_zero_input (a b h : ℝ) (ha : |a| ≤ 1) :
    |ssmStep a b 0 h| ≤ |h| := by
  unfold ssmStep
  simp only [mul_zero, add_zero, abs_mul]
  calc
    |a| * |h| ≤ 1 * |h| := mul_le_mul_of_nonneg_right ha (abs_nonneg h)
    _ = |h| := one_mul _

/-- BIBO stability bound for `ssmStep`: `|a * h + b * u| ≤ ρ * H + B * U`. -/
theorem ssmStep_bibo_bound (a b u h ρ B H U : ℝ)
    (ha : |a| ≤ ρ) (hb : |b| ≤ B) (hh : |h| ≤ H) (hu : |u| ≤ U) :
    |ssmStep a b u h| ≤ ρ * H + B * U := by
  unfold ssmStep
  calc
    |a * h + b * u| ≤ |a * h| + |b * u| := abs_add_le _ _
    _ = |a| * |h| + |b| * |u| := by rw [abs_mul, abs_mul]
    _ ≤ ρ * H + B * U := add_le_add
        (mul_le_mul ha hh (abs_nonneg h) (le_trans (abs_nonneg a) ha))
        (mul_le_mul hb hu (abs_nonneg u) (le_trans (abs_nonneg b) hb))

/-- Tropical SSM state update is monotonically non-decreasing in `(h, u)`. -/
theorem tropSSMStep_monotone (a b : ℝ) {u₁ u₂ h₁ h₂ : ℝ}
    (hu : u₁ ≤ u₂) (hh : h₁ ≤ h₂) :
    tropSSMStep a b u₁ h₁ ≤ tropSSMStep a b u₂ h₂ := by
  unfold tropSSMStep
  exact max_le_max (add_le_add_right hh a) (add_le_add_right hu b)

/-- Tropical SSM update is shift-equivariant under uniform additive offsets `c`. -/
theorem tropSSMStep_shift_equivariant (a b u h c : ℝ) :
    tropSSMStep a b (u + c) (h + c) = tropSSMStep a b u h + c := by
  unfold tropSSMStep
  have h1 : a + (h + c) = (a + h) + c := by ring
  have h2 : b + (u + c) = (b + u) + c := by ring
  rw [h1, h2, max_add]

end Stratum.Universal.TropicalToricSSMInvariants
