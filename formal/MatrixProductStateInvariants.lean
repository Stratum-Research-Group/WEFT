import Mathlib

/-!
  # Formal Verification of MatrixProductStateInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Matrix Product State (MPS) tensor networks:
  linear parameter scaling in site count, monotonicity in bond dimension `χ`,
  unit amplitude normalization, and contraction stability under `|siteVal i| ≤ 1`.
-/

namespace Stratum.Universal.MatrixProductStateInvariants

/-- Dimensions of a uniform Matrix Product State (MPS) chain. -/
structure MPSChainConfig where
  numSites : ℕ
  physDim : ℕ
  bondDim : ℕ
  h_bond : 0 < bondDim

/-- Parameter count `numSites * physDim * bondDim²` of a uniform MPS chain. -/
def mpsParamCount (cfg : MPSChainConfig) : ℕ :=
  cfg.numSites * cfg.physDim * cfg.bondDim * cfg.bondDim

/-- Product contraction amplitude `∏ i, siteVal[i]` of a rank-1 MPS state. -/
def mpsContractRank1 {n : ℕ} (siteVal : Fin n → ℝ) : ℝ :=
  ∏ i : Fin n, siteVal i

/-- Adding one site increases MPS parameter count linearly by `physDim * bondDim²`. -/
theorem mpsParamCount_linear_in_sites (n d χ : ℕ) (h : 0 < χ) :
    mpsParamCount ⟨n + 1, d, χ, h⟩ = mpsParamCount ⟨n, d, χ, h⟩ + d * χ * χ := by
  unfold mpsParamCount
  dsimp only
  ring

/-- MPS parameter count is monotonically non-decreasing in bond dimension `χ`. -/
theorem mpsParamCount_mono_bond (n d χ₁ χ₂ : ℕ) (h₁ : 0 < χ₁) (h₂ : 0 < χ₂)
    (h_le : χ₁ ≤ χ₂) :
    mpsParamCount ⟨n, d, χ₁, h₁⟩ ≤ mpsParamCount ⟨n, d, χ₂, h₂⟩ := by
  unfold mpsParamCount
  dsimp only
  have h_sq : χ₁ * χ₁ ≤ χ₂ * χ₂ := Nat.mul_le_mul h_le h_le
  calc
    n * d * χ₁ * χ₁ = n * d * (χ₁ * χ₁) := by ring
    _ ≤ n * d * (χ₂ * χ₂) := Nat.mul_le_mul_left (n * d) h_sq
    _ = n * d * χ₂ * χ₂ := by ring

/-- Rank-1 MPS contraction with all-one site tensors evaluates to `1`. -/
theorem mpsContractRank1_ones (n : ℕ) :
    mpsContractRank1 (fun _ : Fin n => (1 : ℝ)) = 1 := by
  unfold mpsContractRank1
  simp

/-- Contraction stability: if `∀ i, |siteVal i| ≤ 1`, then `|∏ i, siteVal i| ≤ 1`. -/
theorem mpsContractRank1_bounded {n : ℕ} (siteVal : Fin n → ℝ)
    (h_bound : ∀ i, |siteVal i| ≤ 1) :
    |mpsContractRank1 siteVal| ≤ 1 := by
  unfold mpsContractRank1
  rw [Finset.abs_prod]
  exact Finset.prod_le_one (fun i _ => abs_nonneg (siteVal i)) (fun i _ => h_bound i)

end Stratum.Universal.MatrixProductStateInvariants
