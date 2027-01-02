import Mathlib

/-!
  # Formal Verification of ChoroidPlexusInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Choroid plexus cerebrospinal fluid (CSF) secretion dynamics,
  aquaporin-1 osmotic transport, and intracranial CSF volume balance.
-/

namespace Stratum.Universal.ChoroidPlexusInvariants

/-- Choroid plexus CSF secretion and arachnoid reabsorption state. -/
structure CSFCompartment where
  secretionRate : ℝ
  reabsorptionConductance : ℝ
  intracranialPressure : ℝ
  venousSinusPressure : ℝ
  sec_nonneg : 0 ≤ secretionRate
  cond_pos : 0 < reabsorptionConductance

/-- Net CSF volume rate `dV/dt = Q_sec - C_out * (P_icp - P_vs)`. -/
def netCSFRate (c : CSFCompartment) : ℝ :=
  c.secretionRate - c.reabsorptionConductance * (c.intracranialPressure - c.venousSinusPressure)

/-- Davson steady-state intracranial pressure `P_eq = P_vs + Q_sec / C_out`. -/
noncomputable def davsonEquilibriumPressure (c : CSFCompartment) : ℝ :=
  c.venousSinusPressure + c.secretionRate / c.reabsorptionConductance

theorem davsonEquilibrium_zero_net_rate (c : CSFCompartment) :
    netCSFRate ⟨c.secretionRate, c.reabsorptionConductance,
      davsonEquilibriumPressure c, c.venousSinusPressure, c.sec_nonneg, c.cond_pos⟩ = 0 := by
  unfold netCSFRate davsonEquilibriumPressure
  dsimp only
  have hc : c.reabsorptionConductance ≠ 0 := ne_of_gt c.cond_pos
  field_simp
  ring

theorem davsonEquilibrium_ge_venous (c : CSFCompartment) :
    c.venousSinusPressure ≤ davsonEquilibriumPressure c := by
  unfold davsonEquilibriumPressure
  exact le_add_of_nonneg_right (div_nonneg c.sec_nonneg (le_of_lt c.cond_pos))

theorem netCSFRate_monotone_secretion {q₁ q₂ cond pICP pVS : ℝ}
    (hq : q₁ ≤ q₂) (h1 : 0 ≤ q₁) (h2 : 0 ≤ q₂) (hc : 0 < cond) :
    netCSFRate ⟨q₁, cond, pICP, pVS, h1, hc⟩ ≤
      netCSFRate ⟨q₂, cond, pICP, pVS, h2, hc⟩ := by
  unfold netCSFRate
  dsimp only
  linarith

theorem netCSFRate_antitone_icp (q cond p₁ p₂ pVS : ℝ)
    (hq : 0 ≤ q) (hc : 0 < cond) (hp : p₁ ≤ p₂) :
    netCSFRate ⟨q, cond, p₂, pVS, hq, hc⟩ ≤
      netCSFRate ⟨q, cond, p₁, pVS, hq, hc⟩ := by
  unfold netCSFRate
  dsimp only
  nlinarith

end Stratum.Universal.ChoroidPlexusInvariants
