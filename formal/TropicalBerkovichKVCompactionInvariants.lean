import Mathlib

/-!
  # Formal Verification of TropicalBerkovichKVCompactionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropical/Berkovich KV-cache compaction:
  tropical max-aggregation bounds, non-negativity of compacted positive-part
  attention mass, total-mass upper bounds, and mask-superset monotonicity.
-/

namespace Stratum.Universal.TropicalBerkovichKVCompactionInvariants

/-- Tropical max-score aggregation `a ⊕ b = max a b`. -/
def tropScoreAdd (a b : ℝ) : ℝ :=
  max a b

/-- Compacted positive-part tropical attention mass under retention mask `mask`. -/
def tropCompactedNorm {n : ℕ} (s : Fin n → ℝ) (mask : Fin n → Bool) : ℝ :=
  ∑ i : Fin n, if mask i then max (s i) 0 else 0

/-- Total uncompacted positive-part tropical attention mass. -/
def tropTotalNorm {n : ℕ} (s : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, max (s i) 0

/-- Tropical max-aggregation dominates its left operand. -/
theorem tropScoreAdd_ge_left (a b : ℝ) :
    a ≤ tropScoreAdd a b :=
  le_max_left a b

/-- Tropical max-aggregation is bounded by `M` iff both operands are bounded by `M`. -/
theorem tropScoreAdd_le_iff (a b M : ℝ) :
    tropScoreAdd a b ≤ M ↔ a ≤ M ∧ b ≤ M :=
  max_le_iff

/-- Compacted positive-part attention mass is always non-negative. -/
theorem tropCompactedNorm_nonneg {n : ℕ} (s : Fin n → ℝ) (mask : Fin n → Bool) :
    0 ≤ tropCompactedNorm s mask := by
  unfold tropCompactedNorm
  refine Finset.sum_nonneg fun i _ => ?_
  cases mask i <;> simp

/-- Compacted attention mass never exceeds total uncompacted attention mass. -/
theorem tropCompactedNorm_le_total {n : ℕ} (s : Fin n → ℝ) (mask : Fin n → Bool) :
    tropCompactedNorm s mask ≤ tropTotalNorm s := by
  unfold tropCompactedNorm tropTotalNorm
  refine Finset.sum_le_sum fun i _ => ?_
  cases mask i <;> simp

/-- Retaining a superset of KV positions (`mask₁ ⊆ mask₂`) never decreases retained mass. -/
theorem tropCompactedNorm_subset_mono {n : ℕ} (s : Fin n → ℝ) (mask₁ mask₂ : Fin n → Bool)
    (h_sub : ∀ i, mask₁ i = true → mask₂ i = true) :
    tropCompactedNorm s mask₁ ≤ tropCompactedNorm s mask₂ := by
  unfold tropCompactedNorm
  refine Finset.sum_le_sum fun i _ => ?_
  cases h1 : mask₁ i <;> cases h2 : mask₂ i
  · exact le_rfl
  · simp
  · exact absurd (h_sub i h1) (by simp [h2])
  · exact le_rfl

end Stratum.Universal.TropicalBerkovichKVCompactionInvariants
