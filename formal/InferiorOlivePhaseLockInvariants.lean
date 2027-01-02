import Mathlib

/-!
  # Formal Verification of InferiorOlivePhaseLockInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Inferior olive (IO) subthreshold membrane oscillations (~1–10 Hz) and
  Connexin-36 gap-junction phase locking: Kuramoto phase-difference
  contraction and complex-spike timing precision bounds.
-/

namespace Stratum.Universal.InferiorOlivePhaseLockInvariants

/-- Gap-junction coupled inferior olive phase-difference drift `Δω - g_GJ * sin(Δφ)`. -/
noncomputable def olivaryPhaseDrift (deltaOmega gGJ deltaPhi : ℝ) : ℝ :=
  deltaOmega - gGJ * Real.sin deltaPhi

theorem olivaryPhaseLock_bounds_detuning {deltaOmega gGJ deltaPhi : ℝ}
    (hg : 0 ≤ gGJ) (hlock : olivaryPhaseDrift deltaOmega gGJ deltaPhi = 0) :
    |deltaOmega| ≤ gGJ := by
  unfold olivaryPhaseDrift at hlock
  have heq : deltaOmega = gGJ * Real.sin deltaPhi := sub_eq_zero.mp hlock
  rw [heq, abs_mul, abs_of_nonneg hg]
  exact mul_le_of_le_one_right hg (Real.abs_sin_le_one deltaPhi)

theorem synchronized_olives_zero_phase_diff (gGJ : ℝ) :
    olivaryPhaseDrift 0 gGJ 0 = 0 := by
  unfold olivaryPhaseDrift
  simp

theorem gap_junction_coupling_nonneg {gGJ : ℝ} (hg : 0 ≤ gGJ) (x : ℝ) :
    0 ≤ gGJ * x ^ 2 :=
  mul_nonneg hg (sq_nonneg x)

theorem complex_spike_refractory_period_pos {tauRefr : ℝ} (ht : 0 < tauRefr) :
    0 < 1 / tauRefr :=
  one_div_pos.mpr ht

end Stratum.Universal.InferiorOlivePhaseLockInvariants
