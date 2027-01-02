import Mathlib

/-!
  # Formal Verification of BerkovichSpacesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Non-archimedean multiplicative seminorms on Banach rings, the strong
  triangle (ultrametric) inequality, and Gauss norm bounds on Tate algebras.
-/

namespace Stratum.Universal.BerkovichSpacesInvariants

/-- A non-archimedean multiplicative seminorm on a ring `A` (a point in `M(A)`). -/
structure BerkovichPoint (A : Type*) [Ring A] where
  val : A → ℝ
  nonneg : ∀ x, 0 ≤ val x
  map_zero : val 0 = 0
  map_one : val 1 = 1
  ultrametric : ∀ x y, val (x + y) ≤ max (val x) (val y)
  submultiplicative : ∀ x y, val (x * y) ≤ val x * val y

theorem berkovich_triangle {A : Type*} [Ring A] (pt : BerkovichPoint A) (x y : A) :
    pt.val (x + y) ≤ pt.val x + pt.val y := by
  have hx := pt.nonneg x
  have hy := pt.nonneg y
  have hu := pt.ultrametric x y
  exact le_trans hu (max_le (le_add_of_nonneg_right hy) (le_add_of_nonneg_left hx))

theorem berkovich_pow_le {A : Type*} [Ring A] (pt : BerkovichPoint A) (x : A) :
    ∀ n : ℕ, pt.val (x ^ n) ≤ (pt.val x) ^ n
  | 0 => by simp [pt.map_one]
  | n + 1 => by
    rw [pow_succ, pow_succ]
    calc pt.val (x ^ n * x)
        ≤ pt.val (x ^ n) * pt.val x := pt.submultiplicative (x ^ n) x
      _ ≤ (pt.val x) ^ n * pt.val x :=
          mul_le_mul_of_nonneg_right (berkovich_pow_le pt x n) (pt.nonneg x)

/-- Gauss seminorm of a truncated Tate polynomial `∑_{i ≤ N} a_i T^i` at radius `r ≥ 0`. -/
noncomputable def gaussNormTrunc (N : ℕ) (a : ℕ → ℝ) (r : ℝ) : ℝ :=
  (Finset.range (N + 1)).sup' (Finset.nonempty_range_iff.mpr (Nat.succ_ne_zero N))
    (fun i => |a i| * r ^ i)

theorem gaussNormTrunc_nonneg (N : ℕ) (a : ℕ → ℝ) {r : ℝ} (hr : 0 ≤ r) :
    0 ≤ gaussNormTrunc N a r := by
  unfold gaussNormTrunc
  have h0 : 0 ∈ Finset.range (N + 1) := Finset.mem_range.mpr (Nat.zero_lt_succ N)
  have hle := Finset.le_sup' (fun i => |a i| * r ^ i) h0
  exact le_trans (mul_nonneg (abs_nonneg (a 0)) (pow_nonneg hr 0)) hle

theorem gaussNormTrunc_ge_term (N : ℕ) (a : ℕ → ℝ) (r : ℝ) {i : ℕ} (hi : i < N + 1) :
    |a i| * r ^ i ≤ gaussNormTrunc N a r := by
  unfold gaussNormTrunc
  exact Finset.le_sup' (fun j => |a j| * r ^ j) (Finset.mem_range.mpr hi)

end Stratum.Universal.BerkovichSpacesInvariants
