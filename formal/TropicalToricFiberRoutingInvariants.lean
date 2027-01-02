import Mathlib

/-!
  # Formal Verification of TropicalToricFiberRoutingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of toric fiber-bundle token routing:
  exact conservation of routed token counts across all `b` fibers
  (`∑ k, fiberLoad π k = n`), per-fiber upper bounds, and global
  capacity feasibility `n ≤ b * cap`.
-/

namespace Stratum.Universal.TropicalToricFiberRoutingInvariants

/-- Number of tokens routed to fiber `k : Fin b` under fiber map `π : Fin n → Fin b`. -/
def fiberLoad {n b : ℕ} (π : Fin n → Fin b) (k : Fin b) : ℕ :=
  (Finset.univ.filter fun i => π i = k).card

/-- Total tokens routed across all `b` fibers equals `n` (exact fiber partition conservation). -/
theorem fiberLoad_sum_eq_tokens {n b : ℕ} (π : Fin n → Fin b) :
    ∑ k : Fin b, fiberLoad π k = n := by
  unfold fiberLoad
  have h_part := Finset.card_eq_sum_card_fiberwise (f := π) (s := (Finset.univ : Finset (Fin n)))
    (t := (Finset.univ : Finset (Fin b))) (fun i _ => Finset.mem_univ (π i))
  simpa [Finset.card_fin] using h_part.symm

/-- Every fiber's load is bounded above by the total token count `n`. -/
theorem fiberLoad_le_tokens {n b : ℕ} (π : Fin n → Fin b) (k : Fin b) :
    fiberLoad π k ≤ n := by
  unfold fiberLoad
  calc
    (Finset.univ.filter fun i : Fin n => π i = k).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
    _ = n := Finset.card_fin n

/-- If every fiber has load at most `cap`, then total tokens satisfy `n ≤ b * cap`. -/
theorem fiberLoad_balanced_capacity {n b : ℕ} (π : Fin n → Fin b) (cap : ℕ)
    (h_cap : ∀ k, fiberLoad π k ≤ cap) :
    n ≤ b * cap := by
  calc
    n = ∑ k : Fin b, fiberLoad π k := (fiberLoad_sum_eq_tokens π).symm
    _ ≤ ∑ _k : Fin b, cap := Finset.sum_le_sum fun k _ => h_cap k
    _ = b * cap := by simp [Finset.sum_const]

end Stratum.Universal.TropicalToricFiberRoutingInvariants
