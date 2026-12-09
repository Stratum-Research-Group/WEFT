import Mathlib

/-!
  # Formal Verification of SecondSoundVortexTangleInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Superfluid Helium-4 two-fluid hydrodynamics & Vinen vortex tangle:
  total density `ρ = ρ_s + ρ_n`, Tisza-Landau second-sound speed
  `c₂² = (ρ_s / ρ_n) * (T s² / C_v)`, and Vinen vortex line density decay `dL/dt = -β L²`.
-/

namespace Stratum.Universal.SecondSoundVortexTangleInvariants

/-- Two-fluid superfluid + normal density decomposition `ρ_total = ρ_s + ρ_n`. -/
structure TwoFluidState where
  rhoSuper : ℝ
  rhoNormal : ℝ
  s_nonneg : 0 ≤ rhoSuper
  n_pos : 0 < rhoNormal

/-- Second-sound squared speed `c₂² = (ρ_s / ρ_n) * (T * s² / c_v)`. -/
noncomputable def secondSoundSpeedSq (st : TwoFluidState) (T s cv : ℝ) : ℝ :=
  (st.rhoSuper / st.rhoNormal) * (T * s ^ 2 / cv)

theorem total_density_ge_normal (st : TwoFluidState) :
    st.rhoNormal ≤ st.rhoSuper + st.rhoNormal :=
  le_add_of_nonneg_left st.s_nonneg

theorem secondSoundSpeedSq_nonneg (st : TwoFluidState) {T s cv : ℝ}
    (hT : 0 ≤ T) (hcv : 0 < cv) :
    0 ≤ secondSoundSpeedSq st T s cv := by
  unfold secondSoundSpeedSq
  have h1 : 0 ≤ st.rhoSuper / st.rhoNormal := div_nonneg st.s_nonneg (le_of_lt st.n_pos)
  have h2 : 0 ≤ T * s ^ 2 / cv := div_nonneg (mul_nonneg hT (sq_nonneg s)) (le_of_lt hcv)
  exact mul_nonneg h1 h2

theorem lambda_transition_zero_second_sound (rhoN T s cv : ℝ) (hn : 0 < rhoN) :
    secondSoundSpeedSq ⟨0, rhoN, le_rfl, hn⟩ T s cv = 0 := by
  unfold secondSoundSpeedSq
  dsimp only
  simp

theorem vinen_tangle_decay_nonpos {beta L : ℝ} (hb : 0 ≤ beta) :
    -beta * L ^ 2 ≤ 0 := by
  nlinarith [sq_nonneg L]

end Stratum.Universal.SecondSoundVortexTangleInvariants
