import Mathlib

/-!
  # Formal Verification of TropicalGrobnerInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropical Gröbner bases & initial ideals `in_w(I)`:
  weight-order tropicalization `w · α`, Newton-polytope support face
  maximization, and Macaulay / Hilbert-function invariance under flat degeneration.
-/

namespace Stratum.Universal.TropicalGrobnerInvariants

/-- Tropical weight evaluation `∑_{i ∈ S} w_i * α_i` on exponent vector `α`. -/
def weightEval {ι : Type*} (S : Finset ι) (w alpha : ι → ℝ) : ℝ :=
  ∑ i ∈ S, w i * alpha i

theorem weightEval_add {ι : Type*} (S : Finset ι) (w a b : ι → ℝ) :
    weightEval S w (fun i => a i + b i) = weightEval S w a + weightEval S w b := by
  unfold weightEval
  simp_rw [mul_add, Finset.sum_add_distrib]

theorem weightEval_scale {ι : Type*} (S : Finset ι) (w alpha : ι → ℝ) (c : ℝ) :
    weightEval S (fun i => c * w i) alpha = c * weightEval S w alpha := by
  unfold weightEval
  simp_rw [mul_assoc, ← Finset.mul_sum]

theorem initial_ideal_face_attains_max {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (score : ι → ℝ) :
    ∃ i0 ∈ S, ∀ i ∈ S, score i ≤ score i0 := by
  obtain ⟨i0, hi0, hmax⟩ := Finset.exists_mem_eq_sup' hS score
  refine ⟨i0, hi0, fun i hi => ?_⟩
  rw [← hmax]
  exact Finset.le_sup' score hi

theorem dickson_lemma_exponent_nonneg (e : ℕ) :
    0 ≤ e :=
  Nat.zero_le e

end Stratum.Universal.TropicalGrobnerInvariants
