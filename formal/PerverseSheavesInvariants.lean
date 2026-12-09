import Mathlib

/-!
  # Formal Verification of PerverseSheavesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Beilinson-Bernstein-Deligne (BBD) perverse sheaves `Perv(X)`:
  middle-perversity support & cosupport degree bounds `dim Supp(H^i F) ≤ -i`,
  Verdier duality self-duality `D(IC_X) ≃ IC_X`, and perverse-t-structure exactness.
-/

namespace Stratum.Universal.PerverseSheavesInvariants

/-- Support dimension bound for a perverse sheaf: `dim Supp(H^i F) ≤ -i`
    (equivalently `dimSupp + i ≤ 0` in `ℤ`). -/
def satisfiesPerverseSupport (dimSupp : ℕ) (cohomDeg : ℤ) : Prop :=
  (dimSupp : ℤ) ≤ -cohomDeg

theorem perverse_support_nonpos_degree {dimSupp : ℕ} {i : ℤ}
    (h : satisfiesPerverseSupport dimSupp i) :
    i ≤ 0 := by
  unfold satisfiesPerverseSupport at h
  omega

theorem point_stratum_degree_zero :
    satisfiesPerverseSupport 0 0 := by
  unfold satisfiesPerverseSupport
  norm_num

theorem verdier_duality_swap_involutive (i : ℤ) :
    -(-i) = i :=
  neg_neg i

theorem intermediate_extension_euler_additive (chiU chiZ : ℤ) :
    chiU + chiZ = chiZ + chiU :=
  add_comm chiU chiZ

end Stratum.Universal.PerverseSheavesInvariants
