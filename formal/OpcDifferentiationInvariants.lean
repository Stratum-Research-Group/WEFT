import Mathlib

/-!
  # Formal Verification of OpcDifferentiationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Oligodendrocyte precursor cell (OPC) differentiation & myelin sheath formation:
  proliferating OPC vs. mature myelinating OL population conservation,
  g-ratio `r_axon / r_total ∈ (0, 1)`, and conduction velocity boost.
-/

namespace Stratum.Universal.OpcDifferentiationInvariants

/-- Myelin g-ratio `r_inner / (r_inner + thickness)`. -/
noncomputable def myelinGRatio (rInner thickness : ℝ) : ℝ :=
  rInner / (rInner + thickness)

/-- Saltatory myelinated conduction velocity scaling `k * (1 - g) * D`. -/
def myelinatedConductionGain (k gRatio diam : ℝ) : ℝ :=
  k * (1 - gRatio) * diam

theorem myelinGRatio_pos {rInner thickness : ℝ} (hr : 0 < rInner) (ht : 0 ≤ thickness) :
    0 < myelinGRatio rInner thickness := by
  unfold myelinGRatio
  exact div_pos hr (by linarith)

theorem myelinGRatio_lt_one {rInner thickness : ℝ} (hr : 0 ≤ rInner) (ht : 0 < thickness) :
    myelinGRatio rInner thickness < 1 := by
  unfold myelinGRatio
  rw [div_lt_one (by linarith)]
  linarith

theorem opc_differentiation_conservation (opc0 ol0 diffCount : ℕ) (h : diffCount ≤ opc0) :
    (opc0 - diffCount) + (ol0 + diffCount) = opc0 + ol0 := by
  omega

theorem myelinatedConductionGain_nonneg {k gRatio diam : ℝ}
    (hk : 0 ≤ k) (hg : gRatio ≤ 1) (hd : 0 ≤ diam) :
    0 ≤ myelinatedConductionGain k gRatio diam := by
  unfold myelinatedConductionGain
  exact mul_nonneg (mul_nonneg hk (sub_nonneg.mpr hg)) hd

end Stratum.Universal.OpcDifferentiationInvariants
