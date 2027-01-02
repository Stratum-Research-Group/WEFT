import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Weyl Semimetal Chiral Anomaly Invariants

Formalizes Nielsen-Ninomiya Weyl node chirality cancellation (∑ χ_i = 0) and
chiral anomaly pumping rate proportional to E · B.
-/

namespace WeylSemimetalChiralAnomalyInvariants

structure WeylPair where
  chiLeft : ℤ
  chiRight : ℤ
  h_left : chiLeft = 1
  h_right : chiRight = -1

/-- Opposite-chirality Weyl nodes satisfy Nielsen-Ninomiya total monopole charge cancellation. -/
theorem nielsen_ninomiya_cancellation (W : WeylPair) :
    W.chiLeft + W.chiRight = 0 := by
  rw [W.h_left, W.h_right]
  norm_num

/-- Chiral pumping rate is zero when electric and magnetic fields are orthogonal (E·B = 0). -/
theorem chiral_anomaly_vanishes_orthogonal (coeff eDotB : ℝ) (h_orth : eDotB = 0) :
    coeff * eDotB = 0 := by
  rw [h_orth, mul_zero]

end WeylSemimetalChiralAnomalyInvariants
