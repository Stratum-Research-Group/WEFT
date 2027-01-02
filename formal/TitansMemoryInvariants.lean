import Mathlib

/-!
  # Formal Verification of TitansMemoryInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Titans surprise-driven neural long-term memory:
  forgetting-gate contraction, zero-surprise momentum decay, full-retention
  identity, and bounded-input BIBO stability of the memory state update.
-/

namespace Stratum.Universal.TitansMemoryInvariants

/-- Scalar Titans memory cell `(mem, momentum)`. -/
@[ext]
structure TitansMemoryState where
  mem : ℝ
  momentum : ℝ

/-- Surprise-driven Titans memory update with forgetting gate `α`,
    momentum decay `η`, and surprise learning rate `θ`. -/
def titansUpdate (α η θ surprise : ℝ) (s : TitansMemoryState) : TitansMemoryState where
  mem := (1 - α) * s.mem + (η * s.momentum - θ * surprise)
  momentum := η * s.momentum - θ * surprise

/-- With zero surprise and zero prior momentum, forgetting gate `α ∈ [0, 1]`
    contracts the memory magnitude. -/
theorem titans_forget_gate_contraction (α η θ m : ℝ) (h0 : 0 ≤ α) (h1 : α ≤ 1) :
    |(titansUpdate α η θ 0 ⟨m, 0⟩).mem| ≤ |m| := by
  unfold titansUpdate
  dsimp only
  simp only [mul_zero, sub_self, add_zero, abs_mul]
  have h_abs : |1 - α| = 1 - α := abs_of_nonneg (sub_nonneg.mpr h1)
  rw [h_abs]
  have h_le : 1 - α ≤ 1 := by linarith
  calc
    (1 - α) * |m| ≤ 1 * |m| := mul_le_mul_of_nonneg_right h_le (abs_nonneg m)
    _ = |m| := one_mul _

/-- With zero surprise and zero prior momentum, updated momentum stays `0`
    and memory decays by `(1 - α)`. -/
theorem titans_zero_surprise_decay (α η θ m : ℝ) :
    (titansUpdate α η θ 0 ⟨m, 0⟩).momentum = 0 ∧
    (titansUpdate α η θ 0 ⟨m, 0⟩).mem = (1 - α) * m := by
  unfold titansUpdate
  dsimp only
  constructor <;> ring

/-- With `α = 0, η = 0, θ = 0`, the Titans memory state is preserved identically. -/
theorem titans_full_retention (surprise m : ℝ) :
    titansUpdate 0 0 0 surprise ⟨m, 0⟩ = ⟨m, 0⟩ := by
  unfold titansUpdate
  ext <;> dsimp only <;> ring

/-- BIBO stability bound: `|(update).mem| ≤ (1 - α) * M + η * P + θ * S`. -/
theorem titans_bounded_update (α η θ surprise : ℝ) (s : TitansMemoryState) (M P S : ℝ)
    (hα1 : α ≤ 1) (hη : 0 ≤ η) (hθ : 0 ≤ θ)
    (hm : |s.mem| ≤ M) (hp : |s.momentum| ≤ P) (hs : |surprise| ≤ S) :
    |(titansUpdate α η θ surprise s).mem| ≤ (1 - α) * M + η * P + θ * S := by
  unfold titansUpdate
  dsimp only
  have h1α : 0 ≤ 1 - α := sub_nonneg.mpr hα1
  calc
    |(1 - α) * s.mem + (η * s.momentum - θ * surprise)|
        ≤ |(1 - α) * s.mem| + |η * s.momentum - θ * surprise| := abs_add_le _ _
    _ ≤ |(1 - α) * s.mem| + (|η * s.momentum| + |θ * surprise|) :=
        add_le_add le_rfl (abs_sub _ _)
    _ = (1 - α) * |s.mem| + (η * |s.momentum| + θ * |surprise|) := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg h1α, abs_of_nonneg hη, abs_of_nonneg hθ]
    _ ≤ (1 - α) * M + (η * P + θ * S) := by
        refine add_le_add
          (mul_le_mul_of_nonneg_left hm h1α)
          (add_le_add (mul_le_mul_of_nonneg_left hp hη) (mul_le_mul_of_nonneg_left hs hθ))
    _ = (1 - α) * M + η * P + θ * S := by ring

end Stratum.Universal.TitansMemoryInvariants
