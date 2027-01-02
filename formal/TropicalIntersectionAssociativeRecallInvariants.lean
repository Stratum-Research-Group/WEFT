import Mathlib

/-!
  # Formal Verification of TropicalIntersectionAssociativeRecallInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of associative key-value memory recall:
  linearity in stored values, zero-value annihilation, and exact noise-free
  associative recall `assocRecall keys values (keys j₀) = values j₀` under
  orthonormal key embeddings.
-/

namespace Stratum.Universal.TropicalIntersectionAssociativeRecallInvariants

/-- Euclidean key-query similarity inner product on `Fin d → ℝ`. -/
def assocDot {d : ℕ} (q k : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, q i * k i

/-- Linear associative memory recall `∑_j ⟨q, keys[j]⟩ * values[j]`. -/
def assocRecall {m d : ℕ} (keys : Fin m → Fin d → ℝ) (values : Fin m → ℝ)
    (q : Fin d → ℝ) : ℝ :=
  ∑ j : Fin m, assocDot q (keys j) * values j

/-- Associative recall is additive in the stored value vector. -/
theorem assocRecall_linear_values {m d : ℕ} (keys : Fin m → Fin d → ℝ)
    (v₁ v₂ : Fin m → ℝ) (q : Fin d → ℝ) :
    assocRecall keys (fun j => v₁ j + v₂ j) q =
      assocRecall keys v₁ q + assocRecall keys v₂ q := by
  unfold assocRecall
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- Storing all-zero values yields exact zero associative recall. -/
theorem assocRecall_zero_values {m d : ℕ} (keys : Fin m → Fin d → ℝ) (q : Fin d → ℝ) :
    assocRecall keys (fun _ => 0) q = 0 := by
  unfold assocRecall
  simp

/-- Exact associative recall: if `keys` are orthonormal to `keys j₀`, querying with
    `keys j₀` recovers `values j₀` with zero cross-talk. -/
theorem assocRecall_exact_orthonormal {m d : ℕ} (keys : Fin m → Fin d → ℝ)
    (values : Fin m → ℝ) (j₀ : Fin m)
    (h_orth : ∀ j : Fin m, assocDot (keys j₀) (keys j) = if j = j₀ then 1 else 0) :
    assocRecall keys values (keys j₀) = values j₀ := by
  unfold assocRecall
  simp_rw [h_orth]
  simp

end Stratum.Universal.TropicalIntersectionAssociativeRecallInvariants
