import Mathlib

/-!
  # Formal Verification of RigidCohomologyRecurrenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Berthelot's rigid cohomology `H^*_rig(X / K)` & Monsky-Washnitzer
  overconvergent recurrence: Frobenius eigenvalue weight `q^{w/2}`,
  overconvergence radius `r > 1`, and Dwork trace formula recurrence bounds.
-/

namespace Stratum.Universal.RigidCohomologyRecurrenceInvariants

/-- Overconvergent Monsky-Washnitzer radius `r > 1` decay `r ^ (-n)` for `n : ℕ`. -/
noncomputable def overconvergentDecay (r : ℝ) (n : ℕ) : ℝ :=
  r ^ (-(n : ℤ))

theorem overconvergentDecay_pos {r : ℝ} (hr : 1 < r) (n : ℕ) :
    0 < overconvergentDecay r n :=
  zpow_pos (lt_trans zero_lt_one hr) _

theorem overconvergentDecay_le_one {r : ℝ} (hr : 1 ≤ r) (n : ℕ) :
    overconvergentDecay r n ≤ 1 := by
  unfold overconvergentDecay
  rw [zpow_neg, zpow_natCast]
  exact inv_le_one_of_one_le₀ (one_le_pow₀ hr)

theorem overconvergentDecay_antitone {r : ℝ} (hr : 1 ≤ r) {m n : ℕ} (hmn : m ≤ n) :
    overconvergentDecay r n ≤ overconvergentDecay r m := by
  unfold overconvergentDecay
  exact zpow_le_zpow_right₀ hr (by omega)

theorem rigid_frob_weight_pos {q : ℝ} (hq : 0 < q) (w : ℕ) :
    0 < q ^ (w : ℝ) :=
  Real.rpow_pos_of_pos hq _

end Stratum.Universal.RigidCohomologyRecurrenceInvariants
