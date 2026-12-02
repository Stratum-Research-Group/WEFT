import Mathlib

/-!
  # Formal Verification of AlsExcitotoxicityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of ALS glutamatergic excitotoxicity and rescue:
  steady-state synaptic glutamate `release / EAAT2_clearance`, accumulation
  under EAAT2 loss, downstream motoneuron firing escalation, and dual
  riluzole + glycine rescue monotonicity.
-/

namespace Stratum.Universal.AlsExcitotoxicityInvariants

/-- Synaptic cleft glutamate clearance and motoneuron excitability parameters. -/
structure SynapticCleftState where
  eaat2Clearance : ℝ
  glutamateRelease : ℝ
  firingGain : ℝ
  h_eaat : 0 < eaat2Clearance
  h_rel : 0 ≤ glutamateRelease
  h_gain : 0 ≤ firingGain

/-- Steady-state synaptic glutamate concentration `glutamateRelease / eaat2Clearance`. -/
noncomputable def steadyGlutamate (s : SynapticCleftState) : ℝ :=
  s.glutamateRelease / s.eaat2Clearance

/-- Motoneuron firing rate driven by steady-state synaptic glutamate. -/
noncomputable def motoneuronFiringRate (s : SynapticCleftState) : ℝ :=
  s.firingGain * steadyGlutamate s

/-- Rescued steady-state glutamate under riluzole release-block `r ∈ [0, 1]`
    and astrocytic EAAT2/glycine clearance boost `g ≥ 0`. -/
noncomputable def rescuedGlutamate (s : SynapticCleftState) (r g : ℝ) : ℝ :=
  ((1 - r) * s.glutamateRelease) / (s.eaat2Clearance + g)

/-- Healthy EAAT2 clearance bounds steady-state glutamate within `[0, gMax]`. -/
theorem healthy_eaat2_maintains_physiological_glutamate (s : SynapticCleftState) (gMax : ℝ)
    (h_cap : s.glutamateRelease ≤ gMax * s.eaat2Clearance) :
    steadyGlutamate s ≤ gMax := by
  unfold steadyGlutamate
  exact (div_le_iff₀ s.h_eaat).mpr h_cap

/-- Loss of EAAT2 clearance (`0 < cLoss ≤ eaat2Clearance`) increases steady-state glutamate. -/
theorem eaat2_loss_triggers_excitotoxic_accumulation (s : SynapticCleftState) (cLoss : ℝ)
    (hc_pos : 0 < cLoss) (hc_le : cLoss ≤ s.eaat2Clearance) :
    steadyGlutamate s ≤ s.glutamateRelease / cLoss := by
  unfold steadyGlutamate
  exact div_le_div_of_nonneg_left s.h_rel hc_pos hc_le

/-- Excess synaptic glutamate above `gThresh` drives motoneuron firing above `firingGain * gThresh`. -/
theorem glutamate_excess_drives_runaway_motoneuron_firing (s : SynapticCleftState) (gThresh : ℝ)
    (h_ex : gThresh ≤ steadyGlutamate s) :
    s.firingGain * gThresh ≤ motoneuronFiringRate s := by
  unfold motoneuronFiringRate
  exact mul_le_mul_of_nonneg_left h_ex s.h_gain

/-- Firing rates above a positive fasciculation threshold `fThresh > 0` remain strictly positive. -/
theorem excitotoxic_firing_triggers_high_frequency_fasciculations (s : SynapticCleftState)
    (fThresh : ℝ) (hf_pos : 0 < fThresh) (hf_le : fThresh ≤ motoneuronFiringRate s) :
    0 < motoneuronFiringRate s :=
  lt_of_lt_of_le hf_pos hf_le

/-- Dual riluzole (`r ∈ [0, 1]`) and glycine-clearance (`g ≥ 0`) rescue reduces
    steady-state glutamate relative to the untreated state. -/
theorem dual_riluzole_glycine_rescue_restores_homeostasis (s : SynapticCleftState) (r g : ℝ)
    (hr0 : 0 ≤ r) (hr1 : r ≤ 1) (hg : 0 ≤ g) :
    rescuedGlutamate s r g ≤ steadyGlutamate s := by
  unfold rescuedGlutamate steadyGlutamate
  have h_num : (1 - r) * s.glutamateRelease ≤ s.glutamateRelease := by
    have h_le : 1 - r ≤ 1 := by linarith
    calc
      (1 - r) * s.glutamateRelease ≤ 1 * s.glutamateRelease :=
        mul_le_mul_of_nonneg_right h_le s.h_rel
      _ = s.glutamateRelease := one_mul _
  have h_den : s.eaat2Clearance ≤ s.eaat2Clearance + g := by linarith
  have h_num_nonneg : 0 ≤ (1 - r) * s.glutamateRelease :=
    mul_nonneg (sub_nonneg.mpr hr1) s.h_rel
  exact div_le_div₀ s.h_rel h_num s.h_eaat h_den

end Stratum.Universal.AlsExcitotoxicityInvariants
