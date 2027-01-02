import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Unitary Shimura Invariants

Formalizes signature (p, q) arithmetic, PEL unitary Shimura variety dimension
pq, and reflexive field degree positivity.
-/

namespace UnitaryShimuraInvariants

structure UnitaryShimuraDatum where
  p : ℕ
  q : ℕ
  reflexDegree : ℕ
  h_p_pos : 0 < p
  h_q_pos : 0 < q
  h_reflex_pos : 1 ≤ reflexDegree

/-- Dimension of a unitary Shimura variety of signature (p, q) is strictly positive. -/
theorem shimura_dim_pos (D : UnitaryShimuraDatum) :
    0 < D.p * D.q := by
  exact Nat.mul_pos D.h_p_pos D.h_q_pos

/-- Reflex field degree of a unitary Shimura datum is at least 1. -/
theorem reflex_degree_pos (D : UnitaryShimuraDatum) :
    0 < D.reflexDegree := by
  have h : 1 ≤ D.reflexDegree := D.h_reflex_pos
  omega

end UnitaryShimuraInvariants
