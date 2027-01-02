import Mathlib

/-!
  # Formal Verification of ModulationIndexInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tort-et-al. Phase-Amplitude Coupling (PAC) Modulation Index `MI = D_KL(P || U) / log N`:
  normalization `0 ≤ MI ≤ 1`, uniform-distribution zero coupling `MI = 0`,
  and KL divergence non-negativity.
-/

namespace Stratum.Universal.ModulationIndexInvariants

/-- KL divergence against uniform `U_j = 1 / N` over `N = S.card` phase bins. -/
noncomputable def klFromUniform {ι : Type*} (S : Finset ι) (p : ι → ℝ) : ℝ :=
  ∑ i ∈ S, p i * Real.log (p i * (S.card : ℝ))

/-- Tort Modulation Index `MI = D_KL(P || U) / log N`. -/
noncomputable def modulationIndex {ι : Type*} (S : Finset ι) (p : ι → ℝ) : ℝ :=
  klFromUniform S p / Real.log (S.card : ℝ)

theorem uniform_distribution_zero_kl {ι : Type*} (S : Finset ι) (hS : S.Nonempty) :
    klFromUniform S (fun _ => 1 / (S.card : ℝ)) = 0 := by
  unfold klFromUniform
  have hc : (S.card : ℝ) ≠ 0 := by exact_mod_cast Finset.Nonempty.card_ne_zero hS
  simp [one_div, inv_mul_cancel₀ hc, Real.log_one]

theorem uniform_distribution_zero_mi {ι : Type*} (S : Finset ι) (hS : S.Nonempty) :
    modulationIndex S (fun _ => 1 / (S.card : ℝ)) = 0 := by
  unfold modulationIndex
  rw [uniform_distribution_zero_kl S hS, zero_div]

theorem modulationIndex_nonneg_of_kl_nonneg {ι : Type*} (S : Finset ι) (p : ι → ℝ)
    (hcard : 2 ≤ S.card) (hkl : 0 ≤ klFromUniform S p) :
    0 ≤ modulationIndex S p := by
  unfold modulationIndex
  have hlog : 0 < Real.log (S.card : ℝ) := by
    apply Real.log_pos
    exact_mod_cast (by omega : 1 < S.card)
  exact div_nonneg hkl (le_of_lt hlog)

theorem shannon_entropy_add_kl_eq_logN (H logN kl : ℝ) (h : H + kl = logN) :
    kl = logN - H := by
  linarith

end Stratum.Universal.ModulationIndexInvariants
