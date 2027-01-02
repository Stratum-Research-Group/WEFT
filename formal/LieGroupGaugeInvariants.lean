import Mathlib

/-!
  # Formal Verification of LieGroupGaugeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of `SO(2)` Lie-group gauge transformations:
  group multiplication associativity, right inverse cancellation, homomorphism
  action on `ℝ²`, and exact `SO(2)` gauge invariance of Euclidean norm.
-/

namespace Stratum.Universal.LieGroupGaugeInvariants

/-- Element of the special orthogonal Lie group `SO(2)` parameterized by `(c, s)` with `c² + s² = 1`. -/
@[ext]
structure SO2Element where
  c : ℝ
  s : ℝ
  h_unit : c ^ 2 + s ^ 2 = 1

/-- Group multiplication in `SO(2)`. -/
def so2Mul (g h : SO2Element) : SO2Element where
  c := g.c * h.c - g.s * h.s
  s := g.s * h.c + g.c * h.s
  h_unit := by
    have hg := g.h_unit
    have hh := h.h_unit
    nlinarith [sq_nonneg (g.c * h.c - g.s * h.s), sq_nonneg (g.s * h.c + g.c * h.s)]

/-- Group inverse in `SO(2)`. -/
def so2Inv (g : SO2Element) : SO2Element where
  c := g.c
  s := -g.s
  h_unit := by
    have hg := g.h_unit
    linarith [show (-g.s) ^ 2 = g.s ^ 2 by ring]

/-- Standard `SO(2)` gauge action on `(x, y) ∈ ℝ²`. -/
def so2Act (g : SO2Element) (x y : ℝ) : ℝ × ℝ :=
  (g.c * x - g.s * y, g.s * x + g.c * y)

/-- `SO(2)` group multiplication is associative. -/
theorem so2Mul_assoc (a b c : SO2Element) :
    so2Mul (so2Mul a b) c = so2Mul a (so2Mul b c) := by
  unfold so2Mul
  ext <;> dsimp only <;> ring

/-- Multiplying any `SO(2)` element by its inverse yields the identity `(1, 0)`. -/
theorem so2Mul_inv_cancel (g : SO2Element) :
    so2Mul g (so2Inv g) = ⟨1, 0, by norm_num⟩ := by
  unfold so2Mul so2Inv
  ext <;> dsimp only
  · linarith [g.h_unit]
  · ring

/-- `SO(2)` gauge transformations preserve squared Euclidean norm `x² + y²` exactly. -/
theorem so2Act_preserves_normSq (g : SO2Element) (x y : ℝ) :
    (so2Act g x y).1 ^ 2 + (so2Act g x y).2 ^ 2 = x ^ 2 + y ^ 2 := by
  unfold so2Act
  dsimp only
  have h_eq : (g.c * x - g.s * y) ^ 2 + (g.s * x + g.c * y) ^ 2 =
      (g.c ^ 2 + g.s ^ 2) * (x ^ 2 + y ^ 2) := by
    ring
  rw [h_eq, g.h_unit, one_mul]

/-- The `SO(2)` gauge action is a group homomorphism on `ℝ²`. -/
theorem so2Act_compose (g h : SO2Element) (x y : ℝ) :
    so2Act g (so2Act h x y).1 (so2Act h x y).2 = so2Act (so2Mul g h) x y := by
  unfold so2Act so2Mul
  ext <;> dsimp only <;> ring

end Stratum.Universal.LieGroupGaugeInvariants
