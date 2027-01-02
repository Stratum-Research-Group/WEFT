import Mathlib

/-!
  # Formal Verification of TropicalConvexityKVInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropically convex KV-cache polytopes:
  tropical convex combinations `max (α + u) (β + v)`, idempotence, commutativity,
  upper-bound preservation, and closure of coordinate hyperboxes under
  normalized (`max α β = 0`) tropical convex combinations.
-/

namespace Stratum.Universal.TropicalConvexityKVInvariants

/-- Tropical convex combination `(α ⊗ u) ⊕ (β ⊗ v)` at coordinate `i`. -/
def tropConv {n : ℕ} (α β : ℝ) (u v : Fin n → ℝ) (i : Fin n) : ℝ :=
  max (α + u i) (β + v i)

/-- Coordinate hyperbox `[lo, hi]` in `ℝ^n`. -/
def inTropicalBox {n : ℕ} (lo hi x : Fin n → ℝ) : Prop :=
  ∀ i : Fin n, lo i ≤ x i ∧ x i ≤ hi i

/-- Tropical convex combination with weights `(0, 0)` on identical vectors is idempotent. -/
theorem tropConv_idem {n : ℕ} (u : Fin n → ℝ) (i : Fin n) :
    tropConv 0 0 u u i = u i := by
  unfold tropConv
  simp

/-- Tropical convex combination is symmetric under swapping `(α, u)` and `(β, v)`. -/
theorem tropConv_comm {n : ℕ} (α β : ℝ) (u v : Fin n → ℝ) (i : Fin n) :
    tropConv α β u v i = tropConv β α v u i := by
  unfold tropConv
  exact max_comm _ _

/-- Normalized tropical weights (`α ≤ 0, β ≤ 0`) preserve coordinate upper bounds. -/
theorem tropConv_preserves_upper {n : ℕ} (α β : ℝ) (u v hi : Fin n → ℝ)
    (hα : α ≤ 0) (hβ : β ≤ 0)
    (hu : ∀ i, u i ≤ hi i) (hv : ∀ i, v i ≤ hi i) (i : Fin n) :
    tropConv α β u v i ≤ hi i := by
  unfold tropConv
  exact max_le (by linarith [hu i]) (by linarith [hv i])

/-- Every coordinate hyperbox is closed under normalized (`max α β = 0`) tropical
    convex combinations. -/
theorem tropConv_preserves_box {n : ℕ} (α β : ℝ) (lo hi u v : Fin n → ℝ)
    (h_norm : max α β = 0)
    (hu : inTropicalBox lo hi u) (hv : inTropicalBox lo hi v) :
    inTropicalBox lo hi (tropConv α β u v) := by
  have hα : α ≤ 0 := by linarith [le_max_left α β]
  have hβ : β ≤ 0 := by linarith [le_max_right α β]
  intro i
  refine ⟨?_, tropConv_preserves_upper α β u v hi hα hβ (fun j => (hu j).2) (fun j => (hv j).2) i⟩
  unfold tropConv
  rcases max_choice α β with h_left | h_right
  · have hα0 : α = 0 := h_left.symm.trans h_norm
    have h_lo : lo i ≤ α + u i := by linarith [(hu i).1]
    exact le_trans h_lo (le_max_left _ _)
  · have hβ0 : β = 0 := h_right.symm.trans h_norm
    have h_lo : lo i ≤ β + v i := by linarith [(hv i).1]
    exact le_trans h_lo (le_max_right _ _)

end Stratum.Universal.TropicalConvexityKVInvariants
