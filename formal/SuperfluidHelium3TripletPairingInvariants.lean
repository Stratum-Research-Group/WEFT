import Mathlib

/-!
  # Formal Verification of SuperfluidHelium3TripletPairingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Superfluid ³He spin-triplet `p`-wave pairing (A-phase ABM vs. B-phase BW):
  B-phase isotropic gap `Δ_B(k) = Δ₀`, A-phase axial point-node gap
  `Δ_A(θ) = Δ₀ |sin θ|` vanishing at `θ = 0, π`, and quasiparticle dispersion.
-/

namespace Stratum.Universal.SuperfluidHelium3TripletPairingInvariants

/-- ³He-A (Anderson-Brinkman-Morel) polar gap magnitude `Δ₀ * |sin θ|`. -/
noncomputable def he3AGap (delta0 theta : ℝ) : ℝ :=
  delta0 * |Real.sin theta|

/-- ³He-B (Balian-Werthamer) isotropic quasiparticle energy `√(ξ² + Δ₀²)`. -/
noncomputable def he3BEnergy (xi delta0 : ℝ) : ℝ :=
  Real.sqrt (xi ^ 2 + delta0 ^ 2)

theorem he3AGap_le_isotropic {delta0 theta : ℝ} (hd : 0 ≤ delta0) :
    he3AGap delta0 theta ≤ delta0 := by
  unfold he3AGap
  exact mul_le_of_le_one_right hd (Real.abs_sin_le_one theta)

theorem he3A_polar_node_zero (delta0 : ℝ) :
    he3AGap delta0 0 = 0 ∧ he3AGap delta0 Real.pi = 0 := by
  unfold he3AGap
  simp

theorem he3BEnergy_ge_gap (xi : ℝ) {delta0 : ℝ} (hd : 0 ≤ delta0) :
    delta0 ≤ he3BEnergy xi delta0 := by
  unfold he3BEnergy
  calc delta0 = Real.sqrt (delta0 ^ 2) := (Real.sqrt_sq hd).symm
    _ ≤ Real.sqrt (xi ^ 2 + delta0 ^ 2) := Real.sqrt_le_sqrt (le_add_of_nonneg_left (sq_nonneg xi))

theorem triplet_spin_symmetric_l1 :
    (-1 : ℤ) ^ (1 : ℕ) = -1 := by
  norm_num

end Stratum.Universal.SuperfluidHelium3TripletPairingInvariants
