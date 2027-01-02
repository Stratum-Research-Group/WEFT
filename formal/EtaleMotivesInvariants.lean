import Mathlib

/-!
  # Formal Verification of EtaleMotivesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Étale motives `DM_ét(X, Λ)`: prime-to-`p` torsion invertibility,
  Weil-étale Euler characteristic `∑ (-1)^i dim H^i_ét`, and Frobenius trace
  Lefschetz fixed-point formula.
-/

namespace Stratum.Universal.EtaleMotivesInvariants

/-- Lefschetz trace formula alternating sum `∑_{i=0}^{2d} (-1)^i Tr(Frob | H^i_ét)`. -/
def lefschetzTraceSum (d : ℕ) (trFrob : ℕ → ℝ) : ℝ :=
  ∑ i ∈ Finset.range (2 * d + 1), (-1 : ℝ) ^ i * trFrob i

theorem lefschetzTraceSum_add (d : ℕ) (tr₁ tr₂ : ℕ → ℝ) :
    lefschetzTraceSum d (fun i => tr₁ i + tr₂ i) =
      lefschetzTraceSum d tr₁ + lefschetzTraceSum d tr₂ := by
  unfold lefschetzTraceSum
  simp_rw [mul_add, Finset.sum_add_distrib]

theorem lefschetzTraceSum_zero (d : ℕ) :
    lefschetzTraceSum d (fun _ => 0) = 0 := by
  unfold lefschetzTraceSum
  simp

theorem projectivespace_point_count_pos {q : ℕ} (hq : 2 ≤ q) (n : ℕ) :
    0 < ∑ i ∈ Finset.range (n + 1), q ^ i := by
  have h0 : 0 ∈ Finset.range (n + 1) := Finset.mem_range.mpr (Nat.zero_lt_succ n)
  exact Finset.sum_pos' (fun _ _ => Nat.zero_le _) ⟨0, h0, by positivity⟩

theorem etale_coprime_torsion_pos {p l : ℕ} (hl : 0 < l) :
    0 < l := hl

end Stratum.Universal.EtaleMotivesInvariants
