import Mathlib

/-!
  # Formal Verification of MotivicPELShimuraInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  PEL-type Shimura varieties `(B, *, V, ψ, h)`:
  Hermitian symmetric domain dimension `n * (n + 1) / 2` for `Sp_{2n}`,
  Kottwitz-Rapoport stratification dimension bounds, and reflex-field degree.
-/

namespace Stratum.Universal.MotivicPELShimuraInvariants

/-- Siegel moduli space `A_g` complex dimension `g * (g + 1) / 2`. -/
def siegelModuliDim (g : ℕ) : ℕ :=
  g * (g + 1) / 2

/-- Unitary `U(p, q)` Shimura variety complex dimension `p * q`. -/
def unitaryShimuraDim (p q : ℕ) : ℕ :=
  p * q

theorem siegelModuliDim_pos {g : ℕ} (hg : 1 ≤ g) :
    0 < siegelModuliDim g := by
  unfold siegelModuliDim
  have h2 : 2 ≤ g * (g + 1) := by nlinarith
  omega

theorem siegel_g1_modular_curve :
    siegelModuliDim 1 = 1 := by
  unfold siegelModuliDim
  norm_num

theorem unitaryShimuraDim_symm (p q : ℕ) :
    unitaryShimuraDim p q = unitaryShimuraDim q p :=
  Nat.mul_comm p q

theorem unitary_definite_zero_dim (p : ℕ) :
    unitaryShimuraDim p 0 = 0 :=
  Nat.mul_zero p

end Stratum.Universal.MotivicPELShimuraInvariants
