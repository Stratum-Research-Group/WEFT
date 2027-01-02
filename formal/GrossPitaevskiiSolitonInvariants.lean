import Mathlib

/-!
  # Formal Verification of GrossPitaevskiiSolitonInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Gross-Pitaevskii Bose-Einstein condensate (BEC) solitons:
  nonlinear interaction energy `(g / 2) * |ψ|⁴`, healing length `ξ = 1 / √(2 m g n)`,
  and dark-soliton density notch `n(x) = n₀ * (v²/c² + (1 - v²/c²) tanh²(x/ξ))`.
-/

namespace Stratum.Universal.GrossPitaevskiiSolitonInvariants

/-- Healing length `ξ = 1 / √(8 * π * a_s * n)` (parameterized by `k = 2 m g n > 0`). -/
noncomputable def healingLength (k : ℝ) : ℝ :=
  1 / Real.sqrt k

/-- Dark soliton density profile `n₀ * (r + (1 - r) * tanh(x) ^ 2)` where `r = (v/c)² ∈ [0, 1]`. -/
noncomputable def darkSolitonDensity (n0 r x : ℝ) : ℝ :=
  n0 * (r + (1 - r) * (Real.tanh x) ^ 2)

theorem healingLength_pos {k : ℝ} (hk : 0 < k) :
    0 < healingLength k := by
  unfold healingLength
  exact one_div_pos.mpr (Real.sqrt_pos.mpr hk)

theorem darkSolitonDensity_nonneg {n0 r : ℝ} (hn : 0 ≤ n0) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) (x : ℝ) :
    0 ≤ darkSolitonDensity n0 r x := by
  unfold darkSolitonDensity
  have h1r : 0 ≤ 1 - r := sub_nonneg.mpr hr1
  have ht : 0 ≤ (Real.tanh x) ^ 2 := sq_nonneg _
  exact mul_nonneg hn (by nlinarith)

theorem black_soliton_zero_center_density (n0 : ℝ) :
    darkSolitonDensity n0 0 0 = 0 := by
  unfold darkSolitonDensity
  simp

theorem gp_interaction_energy_nonneg {g psiSq : ℝ} (hg : 0 ≤ g) :
    0 ≤ (g / 2) * psiSq ^ 2 := by
  positivity

end Stratum.Universal.GrossPitaevskiiSolitonInvariants
