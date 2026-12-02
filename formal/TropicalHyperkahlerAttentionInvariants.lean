import Mathlib

/-!
  # Formal Verification of TropicalHyperkahlerAttentionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of hyperkähler `(I, J, K)` complex structures
  on `ℝ⁴`: `I² = -1`, `J² = -1`, the quaternionic hyperkähler relation
  `I ∘ J ∘ K = -1`, and isometric preservation of the 4D hyperkähler metric.
-/

namespace Stratum.Universal.TropicalHyperkahlerAttentionInvariants

/-- 4D hyperkähler fiber vector `(x₀, x₁, x₂, x₃)`. -/
@[ext]
structure HVec4 where
  x₀ : ℝ
  x₁ : ℝ
  x₂ : ℝ
  x₃ : ℝ

/-- First hyperkähler complex structure `I` (left multiplication by `i`). -/
def hkI (v : HVec4) : HVec4 :=
  ⟨-v.x₁, v.x₀, -v.x₃, v.x₂⟩

/-- Second hyperkähler complex structure `J` (left multiplication by `j`). -/
def hkJ (v : HVec4) : HVec4 :=
  ⟨-v.x₂, v.x₃, v.x₀, -v.x₁⟩

/-- Third hyperkähler complex structure `K` (left multiplication by `k`). -/
def hkK (v : HVec4) : HVec4 :=
  ⟨-v.x₃, -v.x₂, v.x₁, v.x₀⟩

/-- Squared Euclidean hyperkähler metric `x₀² + x₁² + x₂² + x₃²`. -/
def hkNormSq (v : HVec4) : ℝ :=
  v.x₀ ^ 2 + v.x₁ ^ 2 + v.x₂ ^ 2 + v.x₃ ^ 2

/-- `I² = -1` on `HVec4`. -/
theorem hkI_sq_neg_id (v : HVec4) :
    hkI (hkI v) = ⟨-v.x₀, -v.x₁, -v.x₂, -v.x₃⟩ := by
  unfold hkI
  simp

/-- `J² = -1` on `HVec4`. -/
theorem hkJ_sq_neg_id (v : HVec4) :
    hkJ (hkJ v) = ⟨-v.x₀, -v.x₁, -v.x₂, -v.x₃⟩ := by
  unfold hkJ
  simp

/-- Fundamental hyperkähler quaternion relation `I ∘ J ∘ K = -1`. -/
theorem hkIJK_eq_neg_id (v : HVec4) :
    hkI (hkJ (hkK v)) = ⟨-v.x₀, -v.x₁, -v.x₂, -v.x₃⟩ := by
  unfold hkI hkJ hkK
  simp

/-- The hyperkähler complex structure `I` is an exact metric isometry. -/
theorem hkI_isometry (v : HVec4) :
    hkNormSq (hkI v) = hkNormSq v := by
  unfold hkNormSq hkI
  dsimp only
  ring

end Stratum.Universal.TropicalHyperkahlerAttentionInvariants
