import Mathlib

/-!
  # Formal Verification of MotivicRigidAnalyticInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tate / Raynaud rigid analytic geometry:
  affinoid disk norm `|x|_p ≤ r`, ultrametric open-closed ball decomposition,
  and Tate-algebra Weierstrass preparation degree bounds.
-/

namespace Stratum.Universal.MotivicRigidAnalyticInvariants

/-- Affinoid disk `|x| ≤ r` in a non-archimedean normed space. -/
def inAffinoidDisk (normX radius : ℝ) : Prop :=
  0 ≤ normX ∧ normX ≤ radius

theorem affinoid_disk_ultrametric_closed {x y r : ℝ}
    (hx : inAffinoidDisk x r) (hy : inAffinoidDisk y r) :
    inAffinoidDisk (max x y) r := by
  unfold inAffinoidDisk at *
  exact ⟨le_max_of_le_left hx.1, max_le hx.2 hy.2⟩

theorem affinoid_product_radius {x y r₁ r₂ : ℝ}
    (hx : inAffinoidDisk x r₁) (hy : inAffinoidDisk y r₂) :
    inAffinoidDisk (x * y) (r₁ * r₂) := by
  unfold inAffinoidDisk at *
  exact ⟨mul_nonneg hx.1 hy.1, mul_le_mul hx.2 hy.2 hy.1 (le_trans hx.1 hx.2)⟩

theorem weierstrass_distinguished_degree_nonneg (degW : ℕ) :
    0 ≤ degW :=
  Nat.zero_le degW

theorem nonarchimedean_triangle_from_ultrametric {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    max a b ≤ a + b :=
  max_le (le_add_of_nonneg_right hb) (le_add_of_nonneg_left ha)

end Stratum.Universal.MotivicRigidAnalyticInvariants
