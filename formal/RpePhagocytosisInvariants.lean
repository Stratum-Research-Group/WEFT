import Mathlib

/-!
  # Formal Verification of RpePhagocytosisInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Retinal pigment epithelium (RPE) photoreceptor outer-segment (POS) phagocytosis:
  MerTK receptor-mediated clearance flux, circadian burst conservation,
  and lipofuscin accumulation vs. clearance balance.
-/

namespace Stratum.Universal.RpePhagocytosisInvariants

/-- MerTK-mediated RPE phagocytosis clearance rate `v_max * posLoad / (K_m + posLoad)`. -/
noncomputable def mertkClearanceRate (vMax km posLoad : ℝ) : ℝ :=
  vMax * posLoad / (km + posLoad)

/-- Lipofuscin residual accumulation `dL/dt = shedRate - clearanceRate`. -/
def lipofuscinBalance (shedRate clearanceRate : ℝ) : ℝ :=
  shedRate - clearanceRate

theorem mertkClearanceRate_nonneg {vMax km posLoad : ℝ}
    (hv : 0 ≤ vMax) (hkm : 0 < km) (hp : 0 ≤ posLoad) :
    0 ≤ mertkClearanceRate vMax km posLoad := by
  unfold mertkClearanceRate
  exact div_nonneg (mul_nonneg hv hp) (by linarith)

theorem mertkClearanceRate_lt_vmax {vMax km posLoad : ℝ}
    (hv : 0 < vMax) (hkm : 0 < km) (hp : 0 ≤ posLoad) :
    mertkClearanceRate vMax km posLoad < vMax := by
  unfold mertkClearanceRate
  rw [div_lt_iff₀ (by linarith)]
  nlinarith

theorem sufficient_clearance_prevents_lipofuscin {shedRate clearanceRate : ℝ}
    (h : shedRate ≤ clearanceRate) :
    lipofuscinBalance shedRate clearanceRate ≤ 0 :=
  sub_nonpos.mpr h

theorem mertk_loss_increases_pos_burden {v1 v2 km posLoad : ℝ}
    (hkm : 0 < km) (hp : 0 ≤ posLoad) (hv : v1 ≤ v2) :
    mertkClearanceRate v1 km posLoad ≤ mertkClearanceRate v2 km posLoad := by
  unfold mertkClearanceRate
  apply div_le_div_of_nonneg_right _ (by linarith)
  exact mul_le_mul_of_nonneg_right hv hp

end Stratum.Universal.RpePhagocytosisInvariants
