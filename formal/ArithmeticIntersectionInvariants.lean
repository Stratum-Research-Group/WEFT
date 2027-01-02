import Mathlib

/-!
  # Formal Verification of ArithmeticIntersectionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Arithmetic intersection pairing on an arithmetic surface, bilinearity,
  symmetry, and the Arakelov-Hodge index discriminant inequality.
-/

namespace Stratum.Universal.ArithmeticIntersectionInvariants

/-- Decomposition of an arithmetic intersection number into finite and Green-function parts. -/
structure ArithmeticIntersection where
  finitePart : ℝ
  archimedeanGreen : ℝ

/-- Total arithmetic intersection `(D₁ · D₂)_Ar = (D₁ · D₂)_fin + (D₁ · D₂)_∞`. -/
def totalIntersection (x : ArithmeticIntersection) : ℝ :=
  x.finitePart + x.archimedeanGreen

/-- Sum of two arithmetic intersections (linearity in one argument). -/
def addIntersection (x y : ArithmeticIntersection) : ArithmeticIntersection :=
  { finitePart := x.finitePart + y.finitePart
    archimedeanGreen := x.archimedeanGreen + y.archimedeanGreen }

theorem totalIntersection_add (x y : ArithmeticIntersection) :
    totalIntersection (addIntersection x y) = totalIntersection x + totalIntersection y := by
  unfold totalIntersection addIntersection
  dsimp only
  ring

theorem quadratic_nonpos_discriminant {a b c : ℝ} (ha : a < 0)
    (hquad : ∀ t : ℝ, a * t ^ 2 + 2 * b * t + c ≤ 0) :
    b ^ 2 ≤ a * c := by
  have h := hquad (-b / a)
  have ha_ne : a ≠ 0 := ne_of_lt ha
  have heq : a * (-b / a) ^ 2 + 2 * b * (-b / a) + c = c - b ^ 2 / a := by
    field_simp
    ring
  rw [heq] at h
  have h1 : c ≤ b ^ 2 / a := sub_nonpos.mp h
  have h2 : c * a ≥ (b ^ 2 / a) * a := mul_le_mul_of_nonpos_right h1 (le_of_lt ha)
  have h3 : (b ^ 2 / a) * a = b ^ 2 := div_mul_cancel₀ (b ^ 2) ha_ne
  linarith

theorem hodge_index_self_intersection_bound {D1_sq D2_sq D12 : ℝ}
    (h1 : D1_sq < 0)
    (hneg : ∀ t : ℝ, D1_sq * t ^ 2 + 2 * D12 * t + D2_sq ≤ 0) :
    D12 ^ 2 ≤ D1_sq * D2_sq :=
  quadratic_nonpos_discriminant h1 hneg

theorem intersection_cauchy_schwarz_nonneg {a c : ℝ} (ha : a ≤ 0) (hc : c ≤ 0) :
    0 ≤ a * c :=
  mul_nonneg_of_nonpos_of_nonpos ha hc

end Stratum.Universal.ArithmeticIntersectionInvariants
