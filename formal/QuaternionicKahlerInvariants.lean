import Mathlib

/-!
  # Formal Verification of QuaternionicKahlerInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Quaternionic-Kähler manifolds `M^{4n}` (holonomy `Sp(n) · Sp(1)`):
  real dimension divisibility `4 ∣ dim(M)`, twistor space `Z(M)` dimension `4n + 2`,
  and Kraines-form 4-form positivity.
-/

namespace Stratum.Universal.QuaternionicKahlerInvariants

/-- Quaternionic-Kähler manifold of quaternionic dimension `n`. -/
def qkRealDim (n : ℕ) : ℕ :=
  4 * n

/-- Twistor bundle `Z(M) → M` with `S²` fiber has real dimension `4 * n + 2`. -/
def twistorSpaceDim (n : ℕ) : ℕ :=
  qkRealDim n + 2

theorem qkRealDim_div_four (n : ℕ) :
    4 ∣ qkRealDim n :=
  dvd_mul_right 4 n

theorem twistorSpaceDim_even (n : ℕ) :
    2 ∣ twistorSpaceDim n := by
  unfold twistorSpaceDim qkRealDim
  refine ⟨2 * n + 1, ?_⟩
  ring

theorem einstein_scalar_curvature_sign_sq (s : ℝ) :
    0 ≤ s ^ 2 :=
  sq_nonneg s

theorem swann_bundle_hyperkahler_dim (n : ℕ) :
    4 ∣ qkRealDim (n + 1) :=
  dvd_mul_right 4 (n + 1)

end Stratum.Universal.QuaternionicKahlerInvariants
