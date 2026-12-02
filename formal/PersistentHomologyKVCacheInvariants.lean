import Mathlib

/-!
  # Formal Verification of PersistentHomologyKVCacheInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of persistence-diagram KV-cache pruning:
  non-negativity of bar lifetimes and total persistence, retained feature
  cardinality bounds, and antitonicity in the persistence threshold `ε`.
-/

namespace Stratum.Universal.PersistentHomologyKVCacheInvariants

/-- A persistence-diagram bar `(birth, death)` with `birth ≤ death`. -/
structure PersistencePair where
  birth : ℝ
  death : ℝ
  h_bd : birth ≤ death

/-- Lifetime (persistence) `death - birth` of a topological feature. -/
def persistenceLifetime (p : PersistencePair) : ℝ :=
  p.death - p.birth

/-- Number of topological features whose lifetime meets threshold `ε`. -/
noncomputable def retainedFeatures {n : ℕ} (ε : ℝ) (diag : Fin n → PersistencePair) : ℕ :=
  (Finset.univ.filter fun i => @decide (ε ≤ persistenceLifetime (diag i)) (Classical.propDecidable _)).card

/-- Total persistence `∑ (death - birth)` across all `n` diagram bars. -/
def totalPersistence {n : ℕ} (diag : Fin n → PersistencePair) : ℝ :=
  ∑ i : Fin n, persistenceLifetime (diag i)

/-- Every persistence bar has non-negative lifetime. -/
theorem persistenceLifetime_nonneg (p : PersistencePair) :
    0 ≤ persistenceLifetime p := by
  unfold persistenceLifetime
  exact sub_nonneg.mpr p.h_bd

/-- Total persistence across a diagram is always non-negative. -/
theorem totalPersistence_nonneg {n : ℕ} (diag : Fin n → PersistencePair) :
    0 ≤ totalPersistence diag := by
  unfold totalPersistence
  exact Finset.sum_nonneg fun i _ => persistenceLifetime_nonneg (diag i)

/-- Retained feature count never exceeds the total diagram size `n`. -/
theorem retainedFeatures_le_total {n : ℕ} (ε : ℝ) (diag : Fin n → PersistencePair) :
    retainedFeatures ε diag ≤ n := by
  unfold retainedFeatures
  calc
    (Finset.univ.filter fun i : Fin n =>
        @decide (ε ≤ persistenceLifetime (diag i)) (Classical.propDecidable _) = true).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
    _ = n := Finset.card_fin n

/-- Raising the persistence threshold (`ε₁ ≤ ε₂`) never increases retained features. -/
theorem retainedFeatures_antitone {n : ℕ} {ε₁ ε₂ : ℝ} (hε : ε₁ ≤ ε₂)
    (diag : Fin n → PersistencePair) :
    retainedFeatures ε₂ diag ≤ retainedFeatures ε₁ diag := by
  unfold retainedFeatures
  apply Finset.card_le_card
  intro i hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq] at hi ⊢
  exact le_trans hε hi

end Stratum.Universal.PersistentHomologyKVCacheInvariants
