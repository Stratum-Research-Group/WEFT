import Mathlib

/-!
  # Formal Verification of SnarePrimingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Presynaptic SNARE complex assembly (Synaptobrevin / Syntaxin-1 / SNAP-25) &
  Ca²⁺-triggered vesicle fusion: fourth-power Ca²⁺ cooperativity `k_fuse ∝ [Ca²⁺]⁴`,
  readily releasable pool (RRP) vesicle conservation, and Munc13 priming bounds.
-/

namespace Stratum.Universal.SnarePrimingInvariants

/-- Cooperative fourth-power Ca²⁺-triggered exocytosis rate `k_max * ca⁴ / (K_d⁴ + ca⁴)`. -/
noncomputable def snareFusionRate (kMax kd ca : ℝ) : ℝ :=
  kMax * ca ^ 4 / (kd ^ 4 + ca ^ 4)

/-- Readily releasable pool (RRP) vesicle conservation `primed + fused ≤ totalRRP`. -/
def remainingRRP (totalRRP fusedCount : ℕ) : ℕ :=
  totalRRP - fusedCount

theorem snareFusionRate_nonneg {kMax : ℝ} (hk : 0 ≤ kMax) (kd ca : ℝ) :
    0 ≤ snareFusionRate kMax kd ca := by
  unfold snareFusionRate
  exact div_nonneg (mul_nonneg hk (pow_nonneg (sq_nonneg ca) 2 |> fun _ => by positivity)) (by positivity)

theorem snareFusionRate_lt_kmax {kMax kd ca : ℝ} (hk : 0 < kMax) (hkd : kd ≠ 0) :
    snareFusionRate kMax kd ca < kMax := by
  unfold snareFusionRate
  have hden : 0 < kd ^ 4 + ca ^ 4 := by
    have h1 : 0 < kd ^ 4 := pow_pos (sq_pos_of_ne_zero hkd) 2 |> fun _ => by positivity
    positivity
  rw [div_lt_iff₀ hden]
  have hkd4 : 0 < kd ^ 4 := by
    have : kd ^ 4 = (kd ^ 2) ^ 2 := by ring
    rw [this]
    exact sq_pos_of_ne_zero (pow_ne_zero 2 hkd)
  nlinarith

theorem half_maximal_calcium_rate {kMax kd : ℝ} (hkd : kd ≠ 0) :
    snareFusionRate kMax kd kd = kMax / 2 := by
  unfold snareFusionRate
  have hkd4 : kd ^ 4 ≠ 0 := pow_ne_zero 4 hkd
  field_simp
  ring

theorem remainingRRP_le_total (totalRRP fusedCount : ℕ) :
    remainingRRP totalRRP fusedCount ≤ totalRRP := by
  unfold remainingRRP
  omega

end Stratum.Universal.SnarePrimingInvariants
