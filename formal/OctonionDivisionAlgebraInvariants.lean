import Mathlib

/-!
  # Formal Verification of OctonionDivisionAlgebraInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Cayley-Dickson octonions `𝕆`:
  non-negativity of the octonion norm, conjugation norm invariance,
  Degen's 8-square composition law `‖x * y‖² = ‖x‖² * ‖y‖²`, and
  absence of zero divisors.
-/

namespace Stratum.Universal.OctonionDivisionAlgebraInvariants

/-- Quaternion `(w, x, y, z)` used as a Cayley-Dickson half of an octonion. -/
@[ext]
structure Quat where
  w : ℝ
  x : ℝ
  y : ℝ
  z : ℝ

/-- Squared Euclidean norm on `Quat`. -/
def quatNormSq (q : Quat) : ℝ :=
  q.w ^ 2 + q.x ^ 2 + q.y ^ 2 + q.z ^ 2

/-- Quaternion conjugate. -/
def quatConj (q : Quat) : Quat :=
  ⟨q.w, -q.x, -q.y, -q.z⟩

/-- Quaternion negation. -/
def quatNeg (q : Quat) : Quat :=
  ⟨-q.w, -q.x, -q.y, -q.z⟩

/-- Quaternion addition. -/
def quatAdd (a b : Quat) : Quat :=
  ⟨a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z⟩

/-- Quaternion subtraction. -/
def quatSub (a b : Quat) : Quat :=
  ⟨a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z⟩

/-- Quaternion multiplication. -/
def quatMul (a b : Quat) : Quat where
  w := a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  x := a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y
  y := a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x
  z := a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w

/-- Cayley-Dickson octonion `(lo, hi) ∈ ℍ × ℍ`. -/
@[ext]
structure Octonion where
  lo : Quat
  hi : Quat

/-- Squared 8D norm `‖(lo, hi)‖² = ‖lo‖² + ‖hi‖²`. -/
def octNormSq (o : Octonion) : ℝ :=
  quatNormSq o.lo + quatNormSq o.hi

/-- Octonion conjugation `(lo, hi)* = (lo*, -hi)`. -/
def octConj (o : Octonion) : Octonion where
  lo := quatConj o.lo
  hi := quatNeg o.hi

/-- Cayley-Dickson octonion multiplication. -/
def octMul (x y : Octonion) : Octonion where
  lo := quatSub (quatMul x.lo y.lo) (quatMul (quatConj y.hi) x.hi)
  hi := quatAdd (quatMul y.hi x.lo) (quatMul x.hi (quatConj y.lo))

/-- Octonion squared norm is always non-negative. -/
theorem octNormSq_nonneg (o : Octonion) :
    0 ≤ octNormSq o := by
  unfold octNormSq quatNormSq
  positivity

/-- Octonion conjugation preserves squared norm. -/
theorem octNormSq_conj (o : Octonion) :
    octNormSq (octConj o) = octNormSq o := by
  unfold octNormSq octConj quatNormSq quatConj quatNeg
  dsimp only
  ring

/-- Degen's 8-square composition identity: `‖x * y‖² = ‖x‖² * ‖y‖²`. -/
theorem octNormSq_mul (x y : Octonion) :
    octNormSq (octMul x y) = octNormSq x * octNormSq y := by
  unfold octNormSq octMul quatNormSq quatSub quatAdd quatMul quatConj
  dsimp only
  ring

/-- Normed division algebra property: `‖x * y‖² = 0 ↔ ‖x‖² = 0 ∨ ‖y‖² = 0`. -/
theorem oct_zero_product_iff (x y : Octonion) :
    octNormSq (octMul x y) = 0 ↔ octNormSq x = 0 ∨ octNormSq y = 0 := by
  rw [octNormSq_mul, mul_eq_zero]

end Stratum.Universal.OctonionDivisionAlgebraInvariants
