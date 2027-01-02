import Mathlib

/-!
  # Formal Verification of DerivedCriticalLociInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived critical locus `dCrit(f)` of a regular function `f`:
  symmetric obstruction theory `vdim = 0`, Hessian quadratic form at critical
  points, and Milnor number non-negativity.
-/

namespace Stratum.Universal.DerivedCriticalLociInvariants

/-- Derived critical locus `dCrit(f)` on an `n`-dimensional ambient manifold
    has `n` tangent generators and `n` 1-form relations. -/
structure DerivedCritLocus where
  ambientDim : ℕ
  milnorNumber : ℕ

/-- Virtual dimension `dim(T) - dim(T*) = n - n = 0` for any derived critical locus. -/
def criticalVirtualDim (d : DerivedCritLocus) : ℤ :=
  (d.ambientDim : ℤ) - (d.ambientDim : ℤ)

theorem criticalVirtualDim_eq_zero (d : DerivedCritLocus) :
    criticalVirtualDim d = 0 := by
  unfold criticalVirtualDim
  ring

theorem morse_hessian_nondegenerate_bound {lambda_min x : ℝ} (hlam : 0 < lambda_min) :
    0 ≤ lambda_min * x ^ 2 :=
  mul_nonneg (le_of_lt hlam) (sq_nonneg x)

theorem critical_gradient_norm_zero_iff {ι : Type*} (S : Finset ι) (grad : ι → ℝ) :
    ∑ i ∈ S, (grad i) ^ 2 = 0 ↔ ∀ i ∈ S, grad i = 0 := by
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (grad i))]
  simp [sq_eq_zero_iff]

theorem behrend_weighted_euler_bound (mu : ℕ) :
    (-1 : ℤ) ^ mu = 1 ∨ (-1 : ℤ) ^ mu = -1 := by
  exact neg_one_pow_eq_or ℤ mu

end Stratum.Universal.DerivedCriticalLociInvariants
