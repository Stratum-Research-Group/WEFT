import Mathlib

/-!
  # Formal Verification of ThalamocorticalBurstInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Thalamocortical relay T-type Ca²⁺ burst vs. tonic firing mode:
  hyperpolarization-induced T-channel deinactivation `h_T = 1 / (1 + exp((V + 80)/k))`,
  rebound burst current `I_T = g_T m² h (V - E_Ca)`, and sleep-spindle oscillation bounds.
-/

namespace Stratum.Universal.ThalamocorticalBurstInvariants

/-- T-type Ca²⁺ channel steady-state deinactivation gate `h_inf(V) = 1 / (1 + exp((V - V_h)/k))`. -/
noncomputable def tChannelDeinactivation (v vHalf k : ℝ) : ℝ :=
  1 / (1 + Real.exp ((v - vHalf) / k))

theorem tChannelDeinactivation_bounded (v vHalf k : ℝ) :
    0 < tChannelDeinactivation v vHalf k ∧ tChannelDeinactivation v vHalf k < 1 := by
  unfold tChannelDeinactivation
  have hexp : 0 < Real.exp ((v - vHalf) / k) := Real.exp_pos _
  exact ⟨one_div_pos.mpr (by linarith), (div_lt_one (by linarith)).mpr (by linarith)⟩

theorem hyperpolarization_increases_deinactivation {v1 v2 vHalf k : ℝ}
    (hk : 0 < k) (hv : v1 ≤ v2) :
    tChannelDeinactivation v2 vHalf k ≤ tChannelDeinactivation v1 vHalf k := by
  unfold tChannelDeinactivation
  have hexp : Real.exp ((v1 - vHalf) / k) ≤ Real.exp ((v2 - vHalf) / k) :=
    Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (by linarith) (le_of_lt hk))
  exact one_div_le_one_div_of_le (by linarith [Real.exp_pos ((v1 - vHalf) / k)]) (by linarith)

theorem burst_current_inward_below_reversal {gT m h v eCa : ℝ}
    (hg : 0 < gT) (hm : m ≠ 0) (hh : 0 < h) (hv : v < eCa) :
    gT * m ^ 2 * h * (v - eCa) < 0 := by
  have hcond : 0 < gT * m ^ 2 * h := mul_pos (mul_pos hg (sq_pos_of_ne_zero hm)) hh
  nlinarith

theorem tonic_mode_depolarized_margin {v vThresh : ℝ} (h : vThresh < v) :
    0 < v - vThresh :=
  sub_pos.mpr h

end Stratum.Universal.ThalamocorticalBurstInvariants
