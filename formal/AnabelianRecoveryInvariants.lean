import Mathlib

/-!
  # Formal Verification of AnabelianRecoveryInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of anabelian hyperbolic-curve invariants:
  exact coordinate recovery under non-zero rescaling, identity fixed-point
  recovery, and negativity of the hyperbolic Euler characteristic `2 - 2g - n < 0`.
-/

namespace Stratum.Universal.AnabelianRecoveryInvariants

/-- Hyperbolic algebraic curve of genus `g` with `n` punctures (`2g + n ≥ 3`). -/
structure HyperbolicCurve where
  genus : ℕ
  punctures : ℕ
  h_hyp : 3 ≤ 2 * genus + punctures

/-- Topological Euler characteristic `χ = 2 - 2g - n`. -/
def eulerChar (C : HyperbolicCurve) : ℤ :=
  2 - 2 * (C.genus : ℤ) - (C.punctures : ℤ)

/-- Anabelian coordinate recovery under non-zero gauge rescaling `scale`. -/
noncomputable def reconstructCoord (scale : ℝ) (_h_s : scale ≠ 0) (x : ℝ) : ℝ :=
  (scale * x) / scale

/-- Rescaling and inverse recovery preserve the exact coordinate `x`. -/
theorem reconstruction_preserves_coord (scale : ℝ) (h_s : scale ≠ 0) (x : ℝ) :
    reconstructCoord scale h_s x = x := by
  unfold reconstructCoord
  exact mul_div_cancel_left₀ x h_s

/-- Unit-gauge coordinate recovery leaves `x` fixed. -/
theorem reconstruction_identity_fixed (x : ℝ) :
    reconstructCoord 1 one_ne_zero x = x :=
  reconstruction_preserves_coord 1 one_ne_zero x

/-- Every hyperbolic curve (`2g + n ≥ 3`) has strictly negative Euler characteristic. -/
theorem hyperbolic_euler_char_invariant (C : HyperbolicCurve) :
    eulerChar C < 0 := by
  unfold eulerChar
  have h : 3 ≤ 2 * C.genus + C.punctures := C.h_hyp
  omega

end Stratum.Universal.AnabelianRecoveryInvariants
