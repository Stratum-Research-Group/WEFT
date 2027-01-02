import Mathlib

/-!
  # Formal Verification of SubstantiveComponentInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of spectral principal-component truncation:
  exact energy conservation `retained + residual = total`, non-negativity of
  truncation error, and monotonic error reduction under component supersetting.
-/

namespace Stratum.Universal.SubstantiveComponentInvariants

/-- Non-negative squared singular-value spectrum over `n` components. -/
structure SpectralProfile (n : ℕ) where
  sigmaSq : Fin n → ℝ
  h_nonneg : ∀ i, 0 ≤ sigmaSq i

/-- Total spectral energy `∑ σᵢ²`. -/
def totalSpectralEnergy {n : ℕ} (p : SpectralProfile n) : ℝ :=
  ∑ i : Fin n, p.sigmaSq i

/-- Retained spectral energy under boolean component mask `keep`. -/
def retainedEnergy {n : ℕ} (keep : Fin n → Bool) (p : SpectralProfile n) : ℝ :=
  ∑ i : Fin n, if keep i then p.sigmaSq i else 0

/-- Truncation residual energy `∑_{keep i = false} σᵢ²`. -/
def residualError {n : ℕ} (keep : Fin n → Bool) (p : SpectralProfile n) : ℝ :=
  ∑ i : Fin n, if keep i then 0 else p.sigmaSq i

/-- Exact spectral energy conservation: `retained + residual = total`. -/
theorem spectral_energy_conservation {n : ℕ} (keep : Fin n → Bool) (p : SpectralProfile n) :
    retainedEnergy keep p + residualError keep p = totalSpectralEnergy p := by
  unfold retainedEnergy residualError totalSpectralEnergy
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases keep i <;> simp

/-- Truncation residual energy is always non-negative. -/
theorem residualError_nonneg {n : ℕ} (keep : Fin n → Bool) (p : SpectralProfile n) :
    0 ≤ residualError keep p := by
  unfold residualError
  refine Finset.sum_nonneg fun i _ => ?_
  cases keep i <;> simp [p.h_nonneg i]

/-- Retained spectral energy never exceeds total spectral energy. -/
theorem retainedEnergy_le_total {n : ℕ} (keep : Fin n → Bool) (p : SpectralProfile n) :
    retainedEnergy keep p ≤ totalSpectralEnergy p := by
  have h_cons := spectral_energy_conservation keep p
  have h_res := residualError_nonneg keep p
  linarith

/-- Retaining a superset of components (`keep₁ ⊆ keep₂`) never increases residual error. -/
theorem residualError_monotone_subset {n : ℕ} (keep₁ keep₂ : Fin n → Bool)
    (p : SpectralProfile n) (h_sub : ∀ i, keep₁ i = true → keep₂ i = true) :
    residualError keep₂ p ≤ residualError keep₁ p := by
  unfold residualError
  refine Finset.sum_le_sum fun i _ => ?_
  cases h1 : keep₁ i <;> cases h2 : keep₂ i
  · exact le_rfl
  · simp [p.h_nonneg i]
  · exact absurd (h_sub i h1) (by simp [h2])
  · exact le_rfl

end Stratum.Universal.SubstantiveComponentInvariants
