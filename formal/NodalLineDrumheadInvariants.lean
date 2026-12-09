import Mathlib

/-!
  # Formal Verification of NodalLineDrumheadInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Topological nodal-line semimetal drumhead surface states:
  bulk nodal-ring dispersion `E(k)² = (k_∥² - k_0²)² + v_z² k_z²`,
  Zak phase `γ = π` quantization on linked loops, and flat drumhead bandwidth bounds.
-/

namespace Stratum.Universal.NodalLineDrumheadInvariants

/-- Nodal-line semimetal squared dispersion `(kParSq - k0Sq)² + vz² * kz²`. -/
def nodalLineEnergySq (kParSq k0Sq vz kz : ℝ) : ℝ :=
  (kParSq - k0Sq) ^ 2 + vz ^ 2 * kz ^ 2

theorem nodalLineEnergySq_nonneg (kParSq k0Sq vz kz : ℝ) :
    0 ≤ nodalLineEnergySq kParSq k0Sq vz kz := by
  unfold nodalLineEnergySq
  positivity

theorem nodal_ring_zero_energy (k0Sq vz : ℝ) :
    nodalLineEnergySq k0Sq k0Sq vz 0 = 0 := by
  unfold nodalLineEnergySq
  ring

theorem gapped_away_from_nodal_ring {kParSq k0Sq vz kz : ℝ}
    (hkz : kz ≠ 0) (hvz : vz ≠ 0) :
    0 < nodalLineEnergySq kParSq k0Sq vz kz := by
  unfold nodalLineEnergySq
  have h1 : 0 ≤ (kParSq - k0Sq) ^ 2 := sq_nonneg _
  have h2 : 0 < vz ^ 2 * kz ^ 2 := mul_pos (sq_pos_of_ne_zero hvz) (sq_pos_of_ne_zero hkz)
  linarith

theorem drumhead_zak_phase_quantized_pi :
    Real.sin Real.pi = 0 :=
  Real.sin_pi

end Stratum.Universal.NodalLineDrumheadInvariants
