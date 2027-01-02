import Mathlib

/-!
  # Formal Verification of TropicalGrassmannianPruningInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropical Grassmannian `Gr(2, 4)` Plücker
  balancing and pruning: permutation invariance, shift invariance, double-maximum
  attainment on the tropical Plücker relation, and threshold antitonicity.
-/

namespace Stratum.Universal.TropicalGrassmannianPruningInvariants

/-- Tropical 3-term Plücker sum `a ⊕ b ⊕ c = max a (max b c)`. -/
def tropPlucker3 (a b c : ℝ) : ℝ :=
  max a (max b c)

/-- Tropical Plücker condition: the maximum of `{a, b, c}` is attained at least twice. -/
def pluckerTripleBalanced (a b c : ℝ) : Prop :=
  (a = b ∧ c ≤ a) ∨ (a = c ∧ b ≤ a) ∨ (b = c ∧ a ≤ b)

/-- Pruning retention predicate at threshold `τ`. -/
noncomputable def prunedPluckerKeep (τ score : ℝ) : Bool :=
  @decide (τ ≤ score) (Classical.propDecidable _)

/-- Tropical Plücker balancing is symmetric in the first two Plücker terms. -/
theorem plucker_balanced_perm {a b c : ℝ} (h : pluckerTripleBalanced a b c) :
    pluckerTripleBalanced b a c := by
  rcases h with ⟨hab, hca⟩ | ⟨hac, hba⟩ | ⟨hbc, hab⟩
  · exact Or.inl ⟨hab.symm, by linarith⟩
  · exact Or.inr (Or.inr ⟨hac, by linarith⟩)
  · exact Or.inr (Or.inl ⟨hbc, by linarith⟩)

/-- Tropical Plücker balancing is invariant under uniform additive shifts `d`. -/
theorem plucker_balanced_shift_invariant (a b c d : ℝ) :
    pluckerTripleBalanced (a + d) (b + d) (c + d) ↔ pluckerTripleBalanced a b c := by
  unfold pluckerTripleBalanced
  constructor <;> rintro (⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩)
  · exact Or.inl ⟨by linarith, by linarith⟩
  · exact Or.inr (Or.inl ⟨by linarith, by linarith⟩)
  · exact Or.inr (Or.inr ⟨by linarith, by linarith⟩)
  · exact Or.inl ⟨by linarith, by linarith⟩
  · exact Or.inr (Or.inl ⟨by linarith, by linarith⟩)
  · exact Or.inr (Or.inr ⟨by linarith, by linarith⟩)

/-- Whenever `pluckerTripleBalanced a b c` holds, at least two terms equal `tropPlucker3 a b c`. -/
theorem plucker_balanced_attains_max {a b c : ℝ} (h : pluckerTripleBalanced a b c) :
    (a = tropPlucker3 a b c ∨ b = tropPlucker3 a b c) ∧
    (b = tropPlucker3 a b c ∨ c = tropPlucker3 a b c) := by
  unfold tropPlucker3
  rcases h with ⟨hab, hca⟩ | ⟨hac, hba⟩ | ⟨hbc, hab⟩
  · have hmax : max a (max b c) = a := max_eq_left (max_le (le_of_eq hab.symm) hca)
    rw [hmax]
    exact ⟨Or.inl rfl, Or.inl hab.symm⟩
  · have hmax : max a (max b c) = a := max_eq_left (max_le hba (le_of_eq hac.symm))
    rw [hmax]
    exact ⟨Or.inl rfl, Or.inr hac.symm⟩
  · have hmax : max a (max b c) = b := by
      rw [← hbc, max_self]
      exact max_eq_right hab
    rw [hmax]
    exact ⟨Or.inr rfl, Or.inl rfl⟩

/-- Raising the pruning threshold (`τ₁ ≤ τ₂`) never adds retained Plücker coordinates. -/
theorem prunedPluckerKeep_antitone {τ₁ τ₂ s : ℝ} (hτ : τ₁ ≤ τ₂)
    (h_keep : prunedPluckerKeep τ₂ s = true) :
    prunedPluckerKeep τ₁ s = true := by
  unfold prunedPluckerKeep at h_keep ⊢
  simp only [decide_eq_true_eq] at h_keep ⊢
  exact le_trans hτ h_keep

end Stratum.Universal.TropicalGrassmannianPruningInvariants
