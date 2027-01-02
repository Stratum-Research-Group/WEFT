import Mathlib

/-!
  # Formal Verification of ArithmeticQFTInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bost-Connes / arithmetic quantum field theory partition functions,
  local Euler factors, free energy, and Euclidean decay bounds.
-/

namespace Stratum.Universal.ArithmeticQFTInvariants

/-- Arithmetic partition function over a finite index set of modes `S`
    with energy spectrum `E : ι → ℝ` and inverse temperature `β`. -/
noncomputable def partitionFunction {ι : Type*} (S : Finset ι) (E : ι → ℝ) (β : ℝ) : ℝ :=
  ∑ i ∈ S, Real.exp (-β * E i)

/-- Helmholtz free energy `F(β) = -(1 / β) * log Z(β)`. -/
noncomputable def freeEnergy (Z β : ℝ) : ℝ :=
  -(1 / β) * Real.log Z

/-- Local Euler factor `(1 - p ^ (-s))⁻¹` at prime `p` and inverse temperature `s`. -/
noncomputable def localEulerFactor (p s : ℝ) : ℝ :=
  (1 - p ^ (-s))⁻¹

theorem partitionFunction_pos {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (E : ι → ℝ) (β : ℝ) :
    0 < partitionFunction S E β := by
  unfold partitionFunction
  exact Finset.sum_pos (fun i _ => Real.exp_pos _) hS

theorem localEulerFactor_gt_one {p s : ℝ} (hp : 1 < p) (hs : 0 < s) :
    1 < localEulerFactor p s := by
  unfold localEulerFactor
  have hpow_lt : p ^ (-s) < 1 := Real.rpow_lt_one_of_one_lt_of_neg hp (neg_lt_zero.mpr hs)
  have hpow_pos : 0 < p ^ (-s) := Real.rpow_pos_of_pos (lt_trans zero_lt_one hp) (-s)
  have hsub_pos : 0 < 1 - p ^ (-s) := sub_pos.mpr hpow_lt
  have hsub_lt : 1 - p ^ (-s) < 1 := sub_lt_self 1 hpow_pos
  exact one_lt_inv₀ hsub_pos |>.mpr hsub_lt

theorem euclidean_propagator_le_one {t E : ℝ} (ht : 0 ≤ t) (hE : 0 ≤ E) :
    Real.exp (-t * E) ≤ 1 := by
  rw [Real.exp_le_one_iff]
  nlinarith

theorem partitionFunction_monotone_in_spectrum {ι : Type*} (S : Finset ι)
    (E₁ E₂ : ι → ℝ) {β : ℝ} (hβ : 0 ≤ β) (hE : ∀ i ∈ S, E₁ i ≤ E₂ i) :
    partitionFunction S E₂ β ≤ partitionFunction S E₁ β := by
  unfold partitionFunction
  apply Finset.sum_le_sum
  intro i hi
  apply Real.exp_le_exp.mpr
  nlinarith [hE i hi]

end Stratum.Universal.ArithmeticQFTInvariants
