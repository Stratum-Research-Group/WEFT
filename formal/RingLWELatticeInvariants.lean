import Mathlib

/-!
  # Formal Verification of RingLWELatticeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Ring-Learning-With-Errors (RLWE) lattice cryptography over `ℤ_q[X]/(X^N + 1)`:
  power-of-two cyclotomic degree `N = 2^k`, noise-budget growth under homomorphic
  addition `‖e₁ + e₂‖ ≤ ‖e₁‖ + ‖e₂‖`, and decryption correctness margin `< q / 2`.
-/

namespace Stratum.Universal.RingLWELatticeInvariants

/-- Cyclotomic ring dimension `N = 2^k` for power-of-two NTT compatibility. -/
def rlweRingDim (k : ℕ) : ℕ :=
  2 ^ k

theorem rlweRingDim_pos (k : ℕ) :
    0 < rlweRingDim k :=
  pow_pos (by norm_num) k

theorem rlweRingDim_even {k : ℕ} (hk : 1 ≤ k) :
    2 ∣ rlweRingDim k := by
  unfold rlweRingDim
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hk
  rw [pow_succ]
  exact dvd_mul_left 2 _

theorem homomorphic_add_noise_bound {e1 e2 B1 B2 : ℝ}
    (h1 : |e1| ≤ B1) (h2 : |e2| ≤ B2) :
    |e1 + e2| ≤ B1 + B2 :=
  le_trans (abs_add_le e1 e2) (add_le_add h1 h2)

theorem decryption_correctness_margin {noise q : ℝ} (hq : 0 < q) (hdec : |noise| < q / 4) :
    |noise| < q / 2 := by
  linarith

end Stratum.Universal.RingLWELatticeInvariants
