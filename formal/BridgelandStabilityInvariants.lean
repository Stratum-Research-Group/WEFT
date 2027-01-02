import Mathlib

/-!
  # Formal Verification of BridgelandStabilityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bridgeland stability conditions: central charge Z = (reZ, imZ) in the upper
  half-plane, Harder-Narasimhan slope μ(E) = -Re(Z)/Im(Z), and additivity
  in exact triangles.
-/

namespace Stratum.Universal.BridgelandStabilityInvariants

/-- Central charge `Z(E) = (reZ, imZ) ∈ ℂ` of an object in a triangulated category. -/
structure CentralCharge where
  reZ : ℝ
  imZ : ℝ

/-- Upper half-plane condition `Im Z(E) > 0`. -/
def inUpperHalfPlane (z : CentralCharge) : Prop :=
  0 < z.imZ

/-- Bridgeland slope `μ(E) = -Re(Z(E)) / Im(Z(E))`. -/
noncomputable def bridgelandSlope (z : CentralCharge) : ℝ :=
  -z.reZ / z.imZ

/-- Additivity of central charge along an exact triangle `A → B → C → A[1]`. -/
def addCharge (zA zC : CentralCharge) : CentralCharge :=
  { reZ := zA.reZ + zC.reZ
    imZ := zA.imZ + zC.imZ }

theorem upperHalfPlane_closed_under_extension {zA zC : CentralCharge}
    (hA : inUpperHalfPlane zA) (hC : inUpperHalfPlane zC) :
    inUpperHalfPlane (addCharge zA zC) := by
  unfold inUpperHalfPlane addCharge at *
  dsimp only
  linarith

theorem seesaw_slope_inequality {zA zC : CentralCharge}
    (hA : inUpperHalfPlane zA) (hC : inUpperHalfPlane zC)
    (hslope : bridgelandSlope zA ≤ bridgelandSlope zC) :
    bridgelandSlope zA ≤ bridgelandSlope (addCharge zA zC) ∧
      bridgelandSlope (addCharge zA zC) ≤ bridgelandSlope zC := by
  unfold bridgelandSlope addCharge at *
  unfold inUpperHalfPlane at hA hC
  dsimp only
  have hsum_pos : 0 < zA.imZ + zC.imZ := add_pos hA hC
  have hcross : -zA.reZ * zC.imZ ≤ -zC.reZ * zA.imZ := by
    have h1 := (div_le_div_iff₀ hA hC).mp hslope
    linarith
  constructor
  · rw [div_le_div_iff₀ hA hsum_pos]
    nlinarith
  · rw [div_le_div_iff₀ hsum_pos hC]
    nlinarith

theorem centralCharge_shift_negates (z : CentralCharge) :
    bridgelandSlope ⟨-z.reZ, -z.imZ⟩ = bridgelandSlope z := by
  unfold bridgelandSlope
  dsimp only
  rw [neg_neg, div_neg, neg_div]

theorem mass_triangle_ineq (zA zC : CentralCharge) :
    Real.sqrt ((zA.reZ + zC.reZ) ^ 2 + (zA.imZ + zC.imZ) ^ 2) ≤
      Real.sqrt (zA.reZ ^ 2 + zA.imZ ^ 2) + Real.sqrt (zC.reZ ^ 2 + zC.imZ ^ 2) := by
  have h := norm_add_le (⟨zA.reZ, zA.imZ⟩ : ℂ) (⟨zC.reZ, zC.imZ⟩ : ℂ)
  simpa [Complex.norm_eq_sqrt_sq_add_sq] using h

end Stratum.Universal.BridgelandStabilityInvariants
