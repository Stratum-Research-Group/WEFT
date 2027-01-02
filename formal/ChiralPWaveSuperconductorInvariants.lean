import Mathlib

/-!
  # Formal Verification of ChiralPWaveSuperconductorInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Topological chiral p-wave superconductor (p_x + i p_y):
  Bogoliubov-de Gennes quasiparticle spectrum, Majorana zero-mode condition
  at μ = 0, and bulk-boundary Chern number parity.
-/

namespace Stratum.Universal.ChiralPWaveSuperconductorInvariants

/-- Chiral `p_x + i p_y` BdG squared quasiparticle energy:
    `E(k)² = (ε_k - μ)² + Δ₀² * (kx² + ky²)`. -/
def bdGSquaredEnergy (epsK mu delta0 kx ky : ℝ) : ℝ :=
  (epsK - mu) ^ 2 + delta0 ^ 2 * (kx ^ 2 + ky ^ 2)

/-- Topological Chern-number parity `(-1)^ν` distinguishing weak vs. strong pairing. -/
def majoranaParity (chernNumber : ℤ) : ℤ :=
  (-1 : ℤ) ^ chernNumber.natAbs

theorem bdGSquaredEnergy_nonneg (epsK mu delta0 kx ky : ℝ) :
    0 ≤ bdGSquaredEnergy epsK mu delta0 kx ky := by
  unfold bdGSquaredEnergy
  positivity

theorem bdGSquaredEnergy_gapped_away_from_origin {epsK mu delta0 kx ky : ℝ}
    (hd : delta0 ≠ 0) (hk : 0 < kx ^ 2 + ky ^ 2) :
    0 < bdGSquaredEnergy epsK mu delta0 kx ky := by
  unfold bdGSquaredEnergy
  have h1 : 0 ≤ (epsK - mu) ^ 2 := sq_nonneg _
  have h2 : 0 < delta0 ^ 2 * (kx ^ 2 + ky ^ 2) := mul_pos (sq_pos_of_ne_zero hd) hk
  linarith

theorem zero_mode_at_fermi_origin (delta0 : ℝ) :
    bdGSquaredEnergy 0 0 delta0 0 0 = 0 := by
  unfold bdGSquaredEnergy
  ring

theorem majoranaParity_odd_chern {c : ℤ} (hc : c = 1 ∨ c = -1) :
    majoranaParity c = -1 := by
  unfold majoranaParity
  rcases hc with rfl | rfl <;> norm_num

end Stratum.Universal.ChiralPWaveSuperconductorInvariants
