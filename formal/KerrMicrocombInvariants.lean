import Mathlib

/-!
  # Formal Verification of KerrMicrocombInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Optical Kerr frequency microcomb: free spectral range `FSR = c / (2 π n_g R)`,
  equidistant comb line frequencies `ν_m = ν_0 + m * FSR`, and parametric
  four-wave mixing energy conservation `2 ν_p = ν_s + ν_i`.
-/

namespace Stratum.Universal.KerrMicrocombInvariants

/-- Comb line frequency `ν(m) = ν₀ + m * FSR` for mode index `m : ℤ`. -/
def combLineFreq (nu0 fsr : ℝ) (m : ℤ) : ℝ :=
  nu0 + (m : ℝ) * fsr

/-- Ring resonator free spectral range `FSR = c / (2 * π * n_g * R)`. -/
noncomputable def ringFSR (c nG R : ℝ) : ℝ :=
  c / (2 * Real.pi * nG * R)

theorem four_wave_mixing_energy_conservation (nu0 fsr p m : ℤ) :
    2 * combLineFreq nu0 fsr p =
      combLineFreq nu0 fsr (p + m) + combLineFreq nu0 fsr (p - m) := by
  unfold combLineFreq
  push_cast
  ring

theorem combLine_spacing (nu0 fsr : ℝ) (m : ℤ) :
    combLineFreq nu0 fsr (m + 1) - combLineFreq nu0 fsr m = fsr := by
  unfold combLineFreq
  push_cast
  ring

theorem ringFSR_pos {c nG R : ℝ} (hc : 0 < c) (hn : 0 < nG) (hR : 0 < R) :
    0 < ringFSR c nG R := by
  unfold ringFSR
  exact div_pos hc (by positivity)

theorem four_wave_mixing_real_conservation (nu0 fsr : ℝ) (p m : ℤ) :
    2 * combLineFreq nu0 fsr p =
      combLineFreq nu0 fsr (p + m) + combLineFreq nu0 fsr (p - m) := by
  unfold combLineFreq
  push_cast
  ring

end Stratum.Universal.KerrMicrocombInvariants
