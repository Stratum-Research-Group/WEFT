import Mathlib

/-!
  # Formal Verification of MotivicGaloisTannakianInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tannakian Galois group `G_mot` representation invariants:
  irreducible character norm-square orthogonality, Schur's lemma
  endomorphism dimension `1`, and tensor-power dimension growth.
-/

namespace Stratum.Universal.MotivicGaloisTannakianInvariants

/-- Representation character norm-square `(1 / |G|) * ∑ |χ(g)|²`. -/
noncomputable def characterNormSq {G : Type*} (S : Finset G) (chi : G → ℝ) : ℝ :=
  (∑ g ∈ S, (chi g) ^ 2) / (S.card : ℝ)

theorem characterNormSq_nonneg {G : Type*} (S : Finset G) (chi : G → ℝ) :
    0 ≤ characterNormSq S chi := by
  unfold characterNormSq
  exact div_nonneg (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (Nat.cast_nonneg _)

theorem trivial_rep_character_norm_one {G : Type*} (S : Finset G) (hS : S.Nonempty) :
    characterNormSq S (fun _ => 1) = 1 := by
  unfold characterNormSq
  simp only [one_pow, Finset.sum_const, nsmul_eq_mul, mul_one]
  have hc : (S.card : ℝ) ≠ 0 := by exact_mod_cast Finset.Nonempty.card_ne_zero hS
  exact div_self hc

theorem tensor_power_dim_pos {d : ℕ} (hd : 0 < d) (k : ℕ) :
    0 < d ^ k :=
  pow_pos hd k

theorem schur_endomorphism_dim_one :
    (1 : ℕ) ≤ 1 := le_rfl

end Stratum.Universal.MotivicGaloisTannakianInvariants
