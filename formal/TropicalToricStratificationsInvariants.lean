import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Tropical Toric Stratifications Invariants

Formalizes orbit-cone correspondence and stratum codimension invariants for
tropical toric stratifications.
-/

namespace TropicalToricStratificationsInvariants

structure ToricStratum where
  ambientDim : ℕ
  coneDim : ℕ
  orbitDim : ℕ
  h_duality : coneDim + orbitDim = ambientDim

/-- Stratum codimension equals the defining fan cone dimension. -/
theorem stratum_codimension_eq_cone_dim (S : ToricStratum) :
    S.ambientDim - S.orbitDim = S.coneDim := by
  have h : S.coneDim + S.orbitDim = S.ambientDim := S.h_duality
  omega

/-- Passing to a strictly larger face cone strictly decreases the toric orbit dimension. -/
theorem face_inclusion_reduces_orbit_dim (S1 S2 : ToricStratum)
    (h_amb : S1.ambientDim = S2.ambientDim)
    (h_face : S1.coneDim < S2.coneDim) :
    S2.orbitDim < S1.orbitDim := by
  have h1 : S1.coneDim + S1.orbitDim = S1.ambientDim := S1.h_duality
  have h2 : S2.coneDim + S2.orbitDim = S2.ambientDim := S2.h_duality
  omega

end TropicalToricStratificationsInvariants
