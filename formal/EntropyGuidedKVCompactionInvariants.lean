import Mathlib

/-!
  # Formal Verification of EntropyGuidedKVCompactionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of entropy-guided KV-cache compaction:
  retained-slot capacity bounds, threshold antitonicity, total entropy
  conservation, and upper bounds on evicted entropy mass.
-/

namespace Stratum.Universal.EntropyGuidedKVCompactionInvariants

/-- A cached KV entry annotated with its attention entropy score. -/
structure KVEntry where
  tokenPos : ℕ
  entropy : ℝ
  h_ent : 0 ≤ entropy

/-- Retention predicate: keep entries whose entropy meets threshold `τ`. -/
noncomputable def keepByEntropy (τ : ℝ) (e : KVEntry) : Bool :=
  @decide (τ ≤ e.entropy) (Classical.propDecidable _)

/-- Number of KV entries retained under entropy threshold `τ`. -/
noncomputable def compactedCount {n : ℕ} (τ : ℝ) (cache : Fin n → KVEntry) : ℕ :=
  (Finset.univ.filter fun i => keepByEntropy τ (cache i) = true).card

/-- Total entropy mass across all `n` KV-cache entries. -/
def totalEntropy {n : ℕ} (cache : Fin n → KVEntry) : ℝ :=
  ∑ i : Fin n, (cache i).entropy

/-- Retained entropy mass after compacting with threshold `τ`. -/
noncomputable def retainedEntropy {n : ℕ} (τ : ℝ) (cache : Fin n → KVEntry) : ℝ :=
  ∑ i : Fin n, if keepByEntropy τ (cache i) then (cache i).entropy else 0

/-- Compacted entry count never exceeds the original cache length `n`. -/
theorem compactedCount_le_capacity {n : ℕ} (τ : ℝ) (cache : Fin n → KVEntry) :
    compactedCount τ cache ≤ n := by
  unfold compactedCount
  calc
    (Finset.univ.filter fun i : Fin n => keepByEntropy τ (cache i) = true).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
    _ = n := Finset.card_fin n

/-- Raising the entropy threshold (`τ₁ ≤ τ₂`) never increases the retained count. -/
theorem compactedCount_antitone {n : ℕ} {τ₁ τ₂ : ℝ} (hτ : τ₁ ≤ τ₂) (cache : Fin n → KVEntry) :
    compactedCount τ₂ cache ≤ compactedCount τ₁ cache := by
  unfold compactedCount keepByEntropy
  apply Finset.card_le_card
  intro i hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq] at hi ⊢
  exact le_trans hτ hi

/-- Retained entropy mass never exceeds total pre-compaction entropy mass. -/
theorem retainedEntropy_le_total {n : ℕ} (τ : ℝ) (cache : Fin n → KVEntry) :
    retainedEntropy τ cache ≤ totalEntropy cache := by
  unfold retainedEntropy totalEntropy
  apply Finset.sum_le_sum
  intro i _
  split_ifs
  · exact le_rfl
  · exact (cache i).h_ent

/-- Evicted entropy mass is bounded above by `n * max τ 0`. -/
theorem evictedEntropy_bounded_by_threshold {n : ℕ} (τ : ℝ) (cache : Fin n → KVEntry) :
    totalEntropy cache - retainedEntropy τ cache ≤ (n : ℝ) * max τ 0 := by
  unfold totalEntropy retainedEntropy keepByEntropy
  rw [← Finset.sum_sub_distrib]
  calc
    ∑ i : Fin n, ((cache i).entropy -
        if @decide (τ ≤ (cache i).entropy) (Classical.propDecidable _)
        then (cache i).entropy else 0)
        ≤ ∑ _i : Fin n, max τ 0 := by
          refine Finset.sum_le_sum fun i _ => ?_
          split_ifs with h
          · simp
          · simp only [decide_eq_true_eq] at h
            have hlt : (cache i).entropy < τ := lt_of_not_ge h
            linarith [le_max_left τ 0]
    _ = (n : ℝ) * max τ 0 := by
          simp [Finset.sum_const, nsmul_eq_mul]

end Stratum.Universal.EntropyGuidedKVCompactionInvariants
