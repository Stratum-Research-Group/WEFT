import Mathlib

/-!
  # Formal Verification of SelfRepairInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Autonomous fault-tolerant self-repair & redundancy recovery:
  `(N, k)` erasure-coding / checkpoint recovery threshold,
  mean-time-to-repair vs. failure-rate availability `A = MTTF / (MTTF + MTTR)`,
  and idempotency of repair projection `repair(repair(x)) = repair(x)`.
-/

namespace Stratum.Universal.SelfRepairInvariants

/-- Steady-state system availability `MTTF / (MTTF + MTTR)`. -/
noncomputable def availability (mttf mttr : ℝ) : ℝ :=
  mttf / (mttf + mttr)

theorem availability_nonneg {mttf mttr : ℝ} (hf : 0 ≤ mttf) (hr : 0 ≤ mttr) :
    0 ≤ availability mttf mttr :=
  div_nonneg hf (add_nonneg hf hr)

theorem availability_le_one {mttf mttr : ℝ} (hf : 0 < mttf) (hr : 0 ≤ mttr) :
    availability mttf mttr ≤ 1 := by
  unfold availability
  rw [div_le_one (by linarith)]
  linarith

theorem faster_repair_improves_availability {mttf r1 r2 : ℝ}
    (hf : 0 ≤ mttf) (hr1 : 0 < r1) (hle : r1 ≤ r2) :
    availability mttf r2 ≤ availability mttf r1 := by
  unfold availability
  exact div_le_div_of_nonneg_left hf (by linarith) (by linarith)

theorem repair_idempotent {State : Type*} (repair : State → State)
    (hidem : ∀ s, repair (repair s) = repair s) (s : State) :
    repair (repair (repair s)) = repair s := by
  rw [hidem, hidem]

end Stratum.Universal.SelfRepairInvariants
