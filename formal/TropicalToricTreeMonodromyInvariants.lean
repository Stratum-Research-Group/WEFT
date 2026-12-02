import Mathlib

/-!
  # Formal Verification of TropicalToricTreeMonodromyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of cyclic tree-branch monodromy and unipotent
  shear monodromy: cyclic period invariance, additive shift composition,
  additive homomorphism `T(a) ∘ T(b) = T(a + b)` for unipotent monodromy,
  and invariant-coordinate preservation.
-/

namespace Stratum.Universal.TropicalToricTreeMonodromyInvariants

/-- Cyclic branch-index monodromy shift modulo `k`. -/
def monodromyShift (k step idx : ℕ) : ℕ :=
  (idx + step) % k

/-- 2D unipotent shear monodromy `T(a) : (x, y) ↦ (x + a * y, y)`. -/
def unipotentMonodromy (a : ℝ) (v : ℝ × ℝ) : ℝ × ℝ :=
  (v.1 + a * v.2, v.2)

/-- Shifting by a full cycle `k` returns to `idx % k`. -/
theorem monodromyShift_period (k idx : ℕ) :
    monodromyShift k k idx = idx % k := by
  unfold monodromyShift
  exact Nat.add_mod_right idx k

/-- Cyclic monodromy shifts compose additively modulo `k`. -/
theorem monodromyShift_add (k s₁ s₂ idx : ℕ) :
    monodromyShift k (s₁ + s₂) idx = monodromyShift k s₂ (monodromyShift k s₁ idx) := by
  unfold monodromyShift
  rw [Nat.mod_add_mod, Nat.add_assoc]

/-- Unipotent shear monodromy forms an additive one-parameter group:
    `T(a) (T(b) v) = T(a + b) v`. -/
theorem unipotentMonodromy_add (a b : ℝ) (v : ℝ × ℝ) :
    unipotentMonodromy a (unipotentMonodromy b v) = unipotentMonodromy (a + b) v := by
  unfold unipotentMonodromy
  ext <;> dsimp only
  · ring

/-- Unipotent shear monodromy preserves the invariant fiber coordinate `v.2`. -/
theorem unipotentMonodromy_preserves_second (a : ℝ) (v : ℝ × ℝ) :
    (unipotentMonodromy a v).2 = v.2 := rfl

/-- Zero-parameter unipotent monodromy `T(0)` is the exact identity. -/
theorem unipotentMonodromy_zero (v : ℝ × ℝ) :
    unipotentMonodromy 0 v = v := by
  unfold unipotentMonodromy
  ext <;> dsimp only
  · simp

end Stratum.Universal.TropicalToricTreeMonodromyInvariants
