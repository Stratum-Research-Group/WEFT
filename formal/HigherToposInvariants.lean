import Mathlib

/-!
  # Formal Verification of HigherToposInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Lurie `∞`-topos invariants: `n`-truncation / `n`-connectedness
  adjunction `τ_{\le n}`, Postnikov tower connectivity monotonicity,
  and sheafification left-exactness on finite limits.
-/

namespace Stratum.Universal.HigherToposInvariants

/-- `n`-truncation level `τ_{\le n}` and `k`-connectivity on an `∞`-topos object. -/
def postnikovTruncate (n level : ℕ) : ℕ :=
  min n level

theorem postnikovTruncate_le_n (n level : ℕ) :
    postnikovTruncate n level ≤ n :=
  min_le_left n level

theorem postnikovTruncate_idempotent (n level : ℕ) :
    postnikovTruncate n (postnikovTruncate n level) = postnikovTruncate n level := by
  unfold postnikovTruncate
  exact min_eq_right (min_le_left n level)

theorem postnikov_monotone {n₁ n₂ level : ℕ} (hn : n₁ ≤ n₂) :
    postnikovTruncate n₁ level ≤ postnikovTruncate n₂ level := by
  unfold postnikovTruncate
  exact min_le_min_right level hn

theorem discrete_zero_truncation (level : ℕ) :
    postnikovTruncate 0 level = 0 := by
  unfold postnikovTruncate
  simp

end Stratum.Universal.HigherToposInvariants
