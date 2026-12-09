import Mathlib

/-!
  # Formal Verification of InnerCoreAnisotropyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Earth inner-core seismic velocity anisotropy (hcp-Fe crystal alignment):
  polar vs. equatorial P-wave travel-time residual `δt / t = -δv / v`,
  anisotropy parameter `ε = (v_polar - v_eq) / v_eq`, and travel-time positivity.
-/

namespace Stratum.Universal.InnerCoreAnisotropyInvariants

/-- Hexagonal-close-packed iron (hcp-Fe) seismic anisotropy parameters. -/
structure InnerCoreAnisotropy where
  vEquatorial : ℝ
  vPolar : ℝ
  eq_pos : 0 < vEquatorial
  polar_ge_eq : vEquatorial ≤ vPolar

/-- Fractional seismic velocity anisotropy `(v_polar - v_eq) / v_eq`. -/
noncomputable def fractionalAnisotropy (ic : InnerCoreAnisotropy) : ℝ :=
  (ic.vPolar - ic.vEquatorial) / ic.vEquatorial

/-- P-wave travel time `t = L / v` across chord length `L`. -/
noncomputable def pWaveTravelTime (chordLen vel : ℝ) : ℝ :=
  chordLen / vel

theorem fractionalAnisotropy_nonneg (ic : InnerCoreAnisotropy) :
    0 ≤ fractionalAnisotropy ic := by
  unfold fractionalAnisotropy
  exact div_nonneg (sub_nonneg.mpr ic.polar_ge_eq) (le_of_lt ic.eq_pos)

theorem polar_paths_arrive_faster (ic : InnerCoreAnisotropy) {L : ℝ} (hL : 0 ≤ L) :
    pWaveTravelTime L ic.vPolar ≤ pWaveTravelTime L ic.vEquatorial := by
  unfold pWaveTravelTime
  exact div_le_div_of_nonneg_left hL ic.eq_pos ic.polar_ge_eq

theorem isotropic_core_zero_anisotropy (v : ℝ) (hv : 0 < v) :
    fractionalAnisotropy ⟨v, v, hv, le_rfl⟩ = 0 := by
  unfold fractionalAnisotropy
  simp

theorem pWaveTravelTime_pos {L v : ℝ} (hL : 0 < L) (hv : 0 < v) :
    0 < pWaveTravelTime L v :=
  div_pos hL hv

end Stratum.Universal.InnerCoreAnisotropyInvariants
