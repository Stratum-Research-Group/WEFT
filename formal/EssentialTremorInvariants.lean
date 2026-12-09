import Mathlib

/-!
  # Formal Verification of EssentialTremorInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Olivo-cerebellar essential tremor oscillation model (4–12 Hz):
  inferior olive gap-junction coupling gain, VIM-thalamus DBS attenuation,
  and tremor amplitude suppression bounds.
-/

namespace Stratum.Universal.EssentialTremorInvariants

/-- Tremor oscillation loop with intrinsic olivary drive `A₀ ≥ 0`,
    gap-junction synchrony `g ∈ [0, 1]`, and DBS attenuation `α ∈ [0, 1]`. -/
structure TremorCircuit where
  intrinsicDrive : ℝ
  gapCoupling : ℝ
  dbsAttenuation : ℝ
  drive_nonneg : 0 ≤ intrinsicDrive
  gap_nonneg : 0 ≤ gapCoupling
  gap_le_one : gapCoupling ≤ 1
  dbs_nonneg : 0 ≤ dbsAttenuation
  dbs_le_one : dbsAttenuation ≤ 1

/-- Residual tremor amplitude `(1 - α) * g * A₀`. -/
def residualTremor (c : TremorCircuit) : ℝ :=
  (1 - c.dbsAttenuation) * c.gapCoupling * c.intrinsicDrive

theorem residualTremor_nonneg (c : TremorCircuit) :
    0 ≤ residualTremor c := by
  unfold residualTremor
  exact mul_nonneg (mul_nonneg (sub_nonneg.mpr c.dbs_le_one) c.gap_nonneg) c.drive_nonneg

theorem residualTremor_le_intrinsic (c : TremorCircuit) :
    residualTremor c ≤ c.intrinsicDrive := by
  unfold residualTremor
  have h1 : (1 - c.dbsAttenuation) * c.gapCoupling ≤ 1 := by
    have hsub : 1 - c.dbsAttenuation ≤ 1 := by linarith [c.dbs_nonneg]
    exact mul_le_one₀ hsub c.gap_nonneg c.gap_le_one
  calc (1 - c.dbsAttenuation) * c.gapCoupling * c.intrinsicDrive
      ≤ 1 * c.intrinsicDrive := mul_le_mul_of_nonneg_right h1 c.drive_nonneg
    _ = c.intrinsicDrive := one_mul _

theorem full_dbs_suppresses_tremor (drive gap : ℝ) (hd : 0 ≤ drive) (hg0 : 0 ≤ gap) (hg1 : gap ≤ 1) :
    residualTremor ⟨drive, gap, 1, hd, hg0, hg1, zero_le_one, le_rfl⟩ = 0 := by
  unfold residualTremor
  dsimp only
  ring

theorem tremor_frequency_band_positive {f : ℝ} (hf : 4 ≤ f ∧ f ≤ 12) :
    0 < f := by
  linarith [hf.1]

end Stratum.Universal.EssentialTremorInvariants
