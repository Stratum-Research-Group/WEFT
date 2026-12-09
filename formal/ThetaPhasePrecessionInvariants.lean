import Mathlib

/-!
  # Formal Verification of ThetaPhasePrecessionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  O'Keefe-Recce hippocampal theta-phase precession:
  linear phase-position coupling `φ(x) = φ₀ - κ (x - x₀)`,
  monotonic phase advance across place-field traversal,
  and phase-compression sequence preservation `x₁ < x₂ ⇒ φ(x₂) < φ(x₁)`.
-/

namespace Stratum.Universal.ThetaPhasePrecessionInvariants

/-- Linear theta-phase precession `φ₀ - kappa * (x - x0)`. -/
def placeFieldPhase (phi0 kappa x0 x : ℝ) : ℝ :=
  phi0 - kappa * (x - x0)

theorem theta_phase_precesses {phi0 kappa x0 x1 x2 : ℝ}
    (hk : 0 < kappa) (hx : x1 < x2) :
    placeFieldPhase phi0 kappa x0 x2 < placeFieldPhase phi0 kappa x0 x1 := by
  unfold placeFieldPhase
  nlinarith

theorem placeField_entry_phase (phi0 kappa x0 : ℝ) :
    placeFieldPhase phi0 kappa x0 x0 = phi0 := by
  unfold placeFieldPhase
  ring

theorem placeField_phase_span_nonneg {kappa fieldWidth : ℝ}
    (hk : 0 ≤ kappa) (hw : 0 ≤ fieldWidth) :
    0 ≤ kappa * fieldWidth :=
  mul_nonneg hk hw

theorem sequence_order_preserved_in_theta_cycle {phi1 phi2 dt : ℝ}
    (h1 : phi2 < phi1) (hdt : 0 < dt) :
    0 < (phi1 - phi2) * dt :=
  mul_pos (sub_pos.mpr h1) hdt

end Stratum.Universal.ThetaPhasePrecessionInvariants
