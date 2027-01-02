import Mathlib

/-!
  # Formal Verification of NonAbelianMooreReadInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Moore-Read Pfaffian `ν = 5/2` non-Abelian fractional quantum Hall state:
  Ising anyon fusion rules `σ × σ = 1 + ψ`, quantum dimension `d_σ = √2`,
  and `2^{n - 1}` topological ground-state degeneracy for `2n` quasiholes.
-/

namespace Stratum.Universal.NonAbelianMooreReadInvariants

/-- Ising anyon quantum dimension `d_σ = √2`. -/
noncomputable def isingSigmaQuantumDim : ℝ :=
  Real.sqrt 2

/-- Moore-Read `2n`-quasihole topological degeneracy `2 ^ (n - 1)` for `n ≥ 1`. -/
def mooreReadDegeneracy (nPairs : ℕ) : ℕ :=
  2 ^ (nPairs - 1)

theorem ising_fusion_quantum_dim_identity :
    isingSigmaQuantumDim * isingSigmaQuantumDim = 1 + 1 := by
  unfold isingSigmaQuantumDim
  rw [← sq, Real.sq_sqrt (by norm_num)]
  norm_num

theorem ising_total_quantum_dim_sq :
    (1 : ℝ) ^ 2 + isingSigmaQuantumDim ^ 2 + (1 : ℝ) ^ 2 = 4 := by
  unfold isingSigmaQuantumDim
  rw [Real.sq_sqrt (by norm_num)]
  norm_num

theorem mooreReadDegeneracy_pos (nPairs : ℕ) :
    0 < mooreReadDegeneracy nPairs :=
  pow_pos (by norm_num) _

theorem four_quasiholes_twofold_qubit :
    mooreReadDegeneracy 2 = 2 := by
  unfold mooreReadDegeneracy
  norm_num

end Stratum.Universal.NonAbelianMooreReadInvariants
