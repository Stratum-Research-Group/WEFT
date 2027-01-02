import Mathlib

/-!
  # Formal Verification of TropicalMetricNetworksInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropical metric neural layers:
  shift equivariance `tropLayer(x + c·1) = tropLayer(x) + c`, coordinate
  monotonicity, and exact 1-Lipschitz stability in `L∞`.
-/

namespace Stratum.Universal.TropicalMetricNetworksInvariants

/-- Two-input tropical linear network layer `max (w₀ + x₀) (w₁ + x₁)`. -/
def tropLayer2 (w₀ w₁ x₀ x₁ : ℝ) : ℝ :=
  max (w₀ + x₀) (w₁ + x₁)

/-- Tropical network layers are shift-equivariant under uniform additive offsets `c`. -/
theorem tropLayer2_shift_equivariant (w₀ w₁ x₀ x₁ c : ℝ) :
    tropLayer2 w₀ w₁ (x₀ + c) (x₁ + c) = tropLayer2 w₀ w₁ x₀ x₁ + c := by
  unfold tropLayer2
  have h1 : w₀ + (x₀ + c) = (w₀ + x₀) + c := by ring
  have h2 : w₁ + (x₁ + c) = (w₁ + x₁) + c := by ring
  rw [h1, h2, max_add]

/-- Tropical network evaluation is monotonically non-decreasing in all inputs. -/
theorem tropLayer2_monotone (w₀ w₁ : ℝ) {x₀ y₀ x₁ y₁ : ℝ}
    (hx : x₀ ≤ y₀) (hy : x₁ ≤ y₁) :
    tropLayer2 w₀ w₁ x₀ x₁ ≤ tropLayer2 w₀ w₁ y₀ y₁ := by
  unfold tropLayer2
  exact max_le_max (add_le_add_right hx w₀) (add_le_add_right hy w₁)

/-- Tropical network layers are 1-Lipschitz with respect to the `L∞` input norm. -/
theorem tropLayer2_lipschitz (w₀ w₁ x₀ x₁ y₀ y₁ : ℝ) :
    |tropLayer2 w₀ w₁ x₀ x₁ - tropLayer2 w₀ w₁ y₀ y₁| ≤ max |x₀ - y₀| |x₁ - y₁| := by
  unfold tropLayer2
  rw [abs_sub_le_iff]
  have hx1 : x₀ - y₀ ≤ max |x₀ - y₀| |x₁ - y₁| :=
    le_trans (le_abs_self _) (le_max_left _ _)
  have hy1 : x₁ - y₁ ≤ max |x₀ - y₀| |x₁ - y₁| :=
    le_trans (le_abs_self _) (le_max_right _ _)
  have hx2 : y₀ - x₀ ≤ max |x₀ - y₀| |x₁ - y₁| := by
    rw [abs_sub_comm x₀ y₀]
    exact le_trans (le_abs_self _) (le_max_left _ _)
  have hy2 : y₁ - x₁ ≤ max |x₀ - y₀| |x₁ - y₁| := by
    rw [abs_sub_comm x₁ y₁]
    exact le_trans (le_abs_self _) (le_max_right _ _)
  constructor
  · have h_le : max (w₀ + x₀) (w₁ + x₁) ≤
        max (w₀ + y₀) (w₁ + y₁) + max |x₀ - y₀| |x₁ - y₁| :=
      max_le (le_trans (by linarith) (add_le_add (le_max_left (w₀ + y₀) (w₁ + y₁)) le_rfl))
             (le_trans (by linarith) (add_le_add (le_max_right (w₀ + y₀) (w₁ + y₁)) le_rfl))
    linarith
  · have h_le : max (w₀ + y₀) (w₁ + y₁) ≤
        max (w₀ + x₀) (w₁ + x₁) + max |x₀ - y₀| |x₁ - y₁| :=
      max_le (le_trans (by linarith) (add_le_add (le_max_left (w₀ + x₀) (w₁ + x₁)) le_rfl))
             (le_trans (by linarith) (add_le_add (le_max_right (w₀ + x₀) (w₁ + x₁)) le_rfl))
    linarith

end Stratum.Universal.TropicalMetricNetworksInvariants
