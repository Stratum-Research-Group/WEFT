import Mathlib

/-!
  # Formal Verification of TropicalToricPageTablesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of 2D toric wrap-around KV page tables:
  guaranteed in-bounds linear indexing `(y % H) * W + (x % W) < H * W`,
  periodicity along both toric axes, and injectivity on the fundamental tile.
-/

namespace Stratum.Universal.TropicalToricPageTablesInvariants

/-- Dimensions of a 2D toric page-table grid. -/
structure ToricPageGrid where
  width : ℕ
  height : ℕ
  h_w : 0 < width
  h_h : 0 < height

/-- Total number of physical page slots in the toric grid. -/
def toricCapacity (g : ToricPageGrid) : ℕ :=
  g.height * g.width

/-- Linear physical slot index for toric coordinates `(x, y)`. -/
def toricLinearIdx (g : ToricPageGrid) (x y : ℕ) : ℕ :=
  (y % g.height) * g.width + (x % g.width)

/-- Toric wrap-around addressing always lands strictly within `toricCapacity g`. -/
theorem toricLinearIdx_in_bounds (g : ToricPageGrid) (x y : ℕ) :
    toricLinearIdx g x y < toricCapacity g := by
  unfold toricLinearIdx toricCapacity
  have hx : x % g.width < g.width := Nat.mod_lt x g.h_w
  have hy : y % g.height < g.height := Nat.mod_lt y g.h_h
  calc
    (y % g.height) * g.width + (x % g.width)
        < (y % g.height) * g.width + g.width := Nat.add_lt_add_left hx _
    _ = (y % g.height + 1) * g.width := by ring
    _ ≤ g.height * g.width := Nat.mul_le_mul_right g.width hy

/-- Linear page index is periodic along the `x` axis with period `g.width`. -/
theorem toricLinearIdx_periodic_x (g : ToricPageGrid) (x y : ℕ) :
    toricLinearIdx g (x + g.width) y = toricLinearIdx g x y := by
  unfold toricLinearIdx
  simp

/-- Linear page index is periodic along the `y` axis with period `g.height`. -/
theorem toricLinearIdx_periodic_y (g : ToricPageGrid) (x y : ℕ) :
    toricLinearIdx g x (y + g.height) = toricLinearIdx g x y := by
  unfold toricLinearIdx
  simp

/-- On the fundamental tile `[0, width) × [0, height)`, toric indexing is injective. -/
theorem toricLinearIdx_injective_on_tile (g : ToricPageGrid) {x₁ x₂ y₁ y₂ : ℕ}
    (hx₁ : x₁ < g.width) (hx₂ : x₂ < g.width)
    (hy₁ : y₁ < g.height) (hy₂ : y₂ < g.height)
    (h_eq : toricLinearIdx g x₁ y₁ = toricLinearIdx g x₂ y₂) :
    x₁ = x₂ ∧ y₁ = y₂ := by
  unfold toricLinearIdx at h_eq
  rw [Nat.mod_eq_of_lt hx₁, Nat.mod_eq_of_lt hx₂,
      Nat.mod_eq_of_lt hy₁, Nat.mod_eq_of_lt hy₂] at h_eq
  rw [Nat.mul_comm y₁ g.width, Nat.mul_comm y₂ g.width] at h_eq
  have h_div := congrArg (· / g.width) h_eq
  have h_mod := congrArg (· % g.width) h_eq
  simp only [Nat.mul_add_div g.h_w, Nat.div_eq_of_lt hx₁, Nat.div_eq_of_lt hx₂,
    Nat.add_zero] at h_div
  simp only [Nat.mul_add_mod, Nat.mod_eq_of_lt hx₁, Nat.mod_eq_of_lt hx₂] at h_mod
  exact ⟨h_mod, h_div⟩

end Stratum.Universal.TropicalToricPageTablesInvariants
