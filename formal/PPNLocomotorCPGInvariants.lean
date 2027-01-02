import Mathlib

/-!
  # Formal Verification of PPNLocomotorCPGInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Pedunculopontine nucleus (PPN) mesencephalic locomotor region (MLR)
  central pattern generator (CPG) drive:
  half-center flexor-extensor phase opposition, cadence-frequency monotonicity,
  and stride-speed product `v = f_step * L_stride`.
-/

namespace Stratum.Universal.PPNLocomotorCPGInvariants

/-- Locomotor speed `v = cadence * strideLength` driven by PPN/MLR tonic excitation. -/
def locomotorSpeed (cadence strideLength : ℝ) : ℝ :=
  cadence * strideLength

/-- Half-center CPG phase-opposition residual `cos(φ₁) + cos(φ₁ + π) = 0`. -/
theorem halfCenter_antiphase_cancellation (phi : ℝ) :
    Real.cos phi + Real.cos (phi + Real.pi) = 0 := by
  rw [Real.cos_add_pi]
  ring

theorem locomotorSpeed_nonneg {cadence strideLength : ℝ}
    (hc : 0 ≤ cadence) (hs : 0 ≤ strideLength) :
    0 ≤ locomotorSpeed cadence strideLength :=
  mul_nonneg hc hs

theorem ppn_drive_increases_speed {c₁ c₂ strideLength : ℝ}
    (hs : 0 ≤ strideLength) (hc : c₁ ≤ c₂) :
    locomotorSpeed c₁ strideLength ≤ locomotorSpeed c₂ strideLength := by
  unfold locomotorSpeed
  exact mul_le_mul_of_nonneg_right hc hs

theorem cpg_cycle_period_pos {freq : ℝ} (hf : 0 < freq) :
    0 < 1 / freq :=
  one_div_pos.mpr hf

end Stratum.Universal.PPNLocomotorCPGInvariants
