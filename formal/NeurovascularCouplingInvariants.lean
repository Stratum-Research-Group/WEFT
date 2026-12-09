import Mathlib

/-!
  # Formal Verification of NeurovascularCouplingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Neurovascular coupling (functional hyperemia & BOLD fMRI):
  astrocytic-arteriolar vasodilation radius `r`, Poiseuille cerebral blood flow
  `CBF ∝ r⁴ / η`, and oxygen extraction fraction (OEF) conservation bounds.
-/

namespace Stratum.Universal.NeurovascularCouplingInvariants

/-- Hagen-Poiseuille arteriolar cerebral blood flow `CBF = k_geom * ΔP * r⁴ / η`. -/
noncomputable def cerebralBloodFlow (kGeom deltaP r eta : ℝ) : ℝ :=
  kGeom * deltaP * r ^ 4 / eta

/-- Davis BOLD signal model `M * (1 - (CBF / CBF₀)^{α - β} * (CMRO₂ / CMRO₂₀)^β)`. -/
noncomputable def oxygenDelivery (cbf cAO2 : ℝ) : ℝ :=
  cbf * cAO2

theorem cerebralBloodFlow_pos {kGeom deltaP r eta : ℝ}
    (hk : 0 < kGeom) (hp : 0 < deltaP) (hr : 0 < r) (he : 0 < eta) :
    0 < cerebralBloodFlow kGeom deltaP r eta := by
  unfold cerebralBloodFlow
  exact div_pos (by positivity) he

theorem vasodilation_quartic_cbf_boost {kGeom deltaP r₁ r₂ eta : ℝ}
    (hk : 0 ≤ kGeom) (hp : 0 ≤ deltaP) (hr1 : 0 ≤ r₁) (hle : r₁ ≤ r₂) (he : 0 < eta) :
    cerebralBloodFlow kGeom deltaP r₁ eta ≤ cerebralBloodFlow kGeom deltaP r₂ eta := by
  unfold cerebralBloodFlow
  apply div_le_div_of_nonneg_right _ (le_of_lt he)
  have hr4 : r₁ ^ 4 ≤ r₂ ^ 4 := pow_le_pow_left₀ hr1 hle 4
  exact mul_le_mul_of_nonneg_left hr4 (mul_nonneg hk hp)

theorem oxygenDelivery_nonneg {cbf cAO2 : ℝ} (hc : 0 ≤ cbf) (ho : 0 ≤ cAO2) :
    0 ≤ oxygenDelivery cbf cAO2 :=
  mul_nonneg hc ho

theorem oef_bounded_zero_one {cmro2 o2Deliv : ℝ} (hc : 0 ≤ cmro2) (ho : 0 < o2Deliv)
    (hle : cmro2 ≤ o2Deliv) :
    0 ≤ cmro2 / o2Deliv ∧ cmro2 / o2Deliv ≤ 1 :=
  ⟨div_nonneg hc (le_of_lt ho), (div_le_one ho).mpr hle⟩

end Stratum.Universal.NeurovascularCouplingInvariants
