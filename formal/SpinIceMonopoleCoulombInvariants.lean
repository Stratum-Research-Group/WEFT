import Mathlib

/-!
  # Formal Verification of SpinIceMonopoleCoulombInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Pyrochlore spin-ice emergent magnetic monopoles ("2-in, 2-out" ice rule):
  vertex monopole charge `Q_m = ∑_{i=1}^4 σ_i ∈ {-4, -2, 0, +2, +4}`,
  zero-charge Pauling ground-state manifold, and 3D Coulomb interaction
  `V(r) = -(μ₀ q_m²) / (4 π r)`.
-/

namespace Stratum.Universal.SpinIceMonopoleCoulombInvariants

/-- Spin-ice tetrahedron vertex charge `s1 + s2 + s3 + s4` for `s_i ∈ {±1}`. -/
def vertexMonopoleCharge (s1 s2 s3 s4 : ℤ) : ℤ :=
  s1 + s2 + s3 + s4

/-- Attractive opposite-pole magnetic Coulomb potential `-(k * q^2) / r`. -/
noncomputable def monopoleCoulombPotential (k q r : ℝ) : ℝ :=
  -(k * q ^ 2) / r

theorem two_in_two_out_zero_charge :
    vertexMonopoleCharge 1 1 (-1) (-1) = 0 := by
  unfold vertexMonopoleCharge
  norm_num

theorem vertexMonopoleCharge_even {s1 s2 s3 s4 : ℤ}
    (h1 : s1 = 1 ∨ s1 = -1) (h2 : s2 = 1 ∨ s2 = -1)
    (h3 : s3 = 1 ∨ s3 = -1) (h4 : s4 = 1 ∨ s4 = -1) :
    2 ∣ vertexMonopoleCharge s1 s2 s3 s4 := by
  unfold vertexMonopoleCharge
  rcases h1 with rfl | rfl <;> rcases h2 with rfl | rfl <;>
    rcases h3 with rfl | rfl <;> rcases h4 with rfl | rfl <;> norm_num

theorem monopoleCoulombPotential_nonpos {k q r : ℝ} (hk : 0 ≤ k) (hr : 0 < r) :
    monopoleCoulombPotential k q r ≤ 0 := by
  unfold monopoleCoulombPotential
  exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (mul_nonneg hk (sq_nonneg q))) (le_of_lt hr)

theorem dirac_string_tension_nonneg {sigma len : ℝ} (hs : 0 ≤ sigma) (hl : 0 ≤ len) :
    0 ≤ sigma * len :=
  mul_nonneg hs hl

end Stratum.Universal.SpinIceMonopoleCoulombInvariants
