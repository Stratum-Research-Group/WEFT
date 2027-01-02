import Mathlib

/-!
  # Formal Verification of DCNReboundDisinhibitionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Deep cerebellar nuclei (DCN) post-inhibitory rebound bursting via Purkinje
  disinhibition and T-type Ca²⁺ channel deinactivation.
-/

namespace Stratum.Universal.DCNReboundDisinhibitionInvariants

/-- DCN firing rate `r_DCN = max 0 (r_base + g_rebound * h_T - w_PC * r_PC)`. -/
def dcnFiringRate (rBase gRebound hT wPC rPC : ℝ) : ℝ :=
  max 0 (rBase + gRebound * hT - wPC * rPC)

theorem dcnFiringRate_nonneg (rBase gRebound hT wPC rPC : ℝ) :
    0 ≤ dcnFiringRate rBase gRebound hT wPC rPC :=
  le_max_left 0 _

theorem purkinje_pause_disinhibits_dcn (rBase gRebound hT wPC : ℝ)
    (hw : 0 ≤ wPC) {rPC_high rPC_low : ℝ} (hp : rPC_low ≤ rPC_high) :
    dcnFiringRate rBase gRebound hT wPC rPC_high ≤
      dcnFiringRate rBase gRebound hT wPC rPC_low := by
  unfold dcnFiringRate
  exact max_le_max_left 0 (by nlinarith)

theorem rebound_conductance_boosts_burst (rBase wPC rPC : ℝ)
    {gRebound hT₁ hT₂ : ℝ} (hg : 0 ≤ gRebound) (hh : hT₁ ≤ hT₂) :
    dcnFiringRate rBase gRebound hT₁ wPC rPC ≤
      dcnFiringRate rBase gRebound hT₂ wPC rPC := by
  unfold dcnFiringRate
  exact max_le_max_left 0 (by nlinarith)

theorem strong_purkinje_silences_dcn {rBase gRebound hT wPC rPC : ℝ}
    (h : rBase + gRebound * hT ≤ wPC * rPC) :
    dcnFiringRate rBase gRebound hT wPC rPC = 0 := by
  unfold dcnFiringRate
  exact max_eq_left (sub_nonpos.mpr h)

end Stratum.Universal.DCNReboundDisinhibitionInvariants
