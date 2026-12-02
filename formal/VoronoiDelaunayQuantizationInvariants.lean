-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of Voronoi Polytope & Delaunay Quantization Invariants
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module formalizes exact Euclidean and spherical Voronoi cell geometry in `ℝ^d`:
  1. `dist_sq_expansion`: Polarization identity `‖x - c‖₂² = ‖x‖₂² - 2⟨x, c⟩ + ‖c‖₂²`.
  2. `voronoi_halfspace_characterization`: Exact affine half-space characterization of every Voronoi cell.
  3. `spherical_voronoi_max_cosine`: Equivalence of Euclidean nearest-neighbor Voronoi routing and max inner-product routing on a hypersphere.
  4. `voronoi_cell_convex`: Every Voronoi region in `ℝ^d` is convex under affine/convex combinations.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.VoronoiQuantization

/-- Squared Euclidean distance in `ℝ^d`. -/
def dist_sq {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (x i - y i) ^ 2

/-- Euclidean inner product in `ℝ^d`. -/
def dot {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i * y i

/-- Squared Euclidean norm in `ℝ^d`. -/
def norm_sq {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (x i) ^ 2

/-- Polarization identity for squared Euclidean distance in `ℝ^d`. -/
theorem dist_sq_expansion {d : ℕ} (x c : Fin d → ℝ) :
    dist_sq x c = norm_sq x - 2 * dot x c + norm_sq c := by
  unfold dist_sq norm_sq dot
  simp_rw [sub_sq]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  ring_nf
  have h : (∑ i : Fin d, x i * c i * 2) = 2 * ∑ i : Fin d, x i * c i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  linarith

/-- Half-space characterization: a Voronoi cell in `ℝ^d` is an intersection of linear half-spaces,
    hence a convex polytope / polyhedron. -/
theorem voronoi_halfspace_characterization {d : ℕ} (x ck cj : Fin d → ℝ) :
    dist_sq x ck ≤ dist_sq x cj ↔
      2 * dot x (fun i => cj i - ck i) ≤ norm_sq cj - norm_sq ck := by
  rw [dist_sq_expansion x ck, dist_sq_expansion x cj]
  have h_lin : dot x (fun i => cj i - ck i) = dot x cj - dot x ck := by
    unfold dot
    simp_rw [mul_sub, Finset.sum_sub_distrib]
  rw [h_lin]
  constructor <;> intro h <;> linarith

/-- When codebook vertices lie on a common hypersphere (`‖ck‖₂² = ‖cj‖₂²`),
    nearest-neighbor Voronoi assignment is exact maximum cosine / dot-product routing. -/
theorem spherical_voronoi_max_cosine {d : ℕ} (x ck cj : Fin d → ℝ)
    (h_sphere : norm_sq ck = norm_sq cj) :
    dist_sq x ck ≤ dist_sq x cj ↔ dot x cj ≤ dot x ck := by
  rw [voronoi_halfspace_characterization, h_sphere, sub_self]
  have h_lin : dot x (fun i => cj i - ck i) = dot x cj - dot x ck := by
    unfold dot
    simp_rw [mul_sub, Finset.sum_sub_distrib]
  rw [h_lin]
  constructor <;> intro h <;> linarith

/-- Convexity of Voronoi cells in `ℝ^d`: if `u` and `v` lie in the Voronoi cell of `ck`,
    then any convex combination `a*u + b*v` (`a, b ≥ 0`, `a + b = 1`) remains in `ck`'s cell. -/
theorem voronoi_cell_convex {d : ℕ} (u v ck cj : Fin d → ℝ) (a b : ℝ)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1)
    (hu : dist_sq u ck ≤ dist_sq u cj)
    (hv : dist_sq v ck ≤ dist_sq v cj) :
    dist_sq (fun i => a * u i + b * v i) ck ≤ dist_sq (fun i => a * u i + b * v i) cj := by
  rw [voronoi_halfspace_characterization] at hu hv ⊢
  have h_combo : dot (fun i => a * u i + b * v i) (fun i => cj i - ck i) =
      a * dot u (fun i => cj i - ck i) + b * dot v (fun i => cj i - ck i) := by
    unfold dot
    calc ∑ i : Fin d, (a * u i + b * v i) * (cj i - ck i)
        = ∑ i : Fin d, (a * (u i * (cj i - ck i)) + b * (v i * (cj i - ck i))) := by
          refine Finset.sum_congr rfl (fun i _ => by ring)
      _ = (∑ i : Fin d, a * (u i * (cj i - ck i))) + ∑ i : Fin d, b * (v i * (cj i - ck i)) :=
          Finset.sum_add_distrib
      _ = a * (∑ i : Fin d, u i * (cj i - ck i)) + b * (∑ i : Fin d, v i * (cj i - ck i)) := by
          rw [← Finset.mul_sum, ← Finset.mul_sum]
  rw [h_combo]
  have ha' : a * (2 * dot u (fun i => cj i - ck i)) ≤ a * (norm_sq cj - norm_sq ck) :=
    mul_le_mul_of_nonneg_left hu ha
  have hb' : b * (2 * dot v (fun i => cj i - ck i)) ≤ b * (norm_sq cj - norm_sq ck) :=
    mul_le_mul_of_nonneg_left hv hb
  have h_rhs : a * (norm_sq cj - norm_sq ck) + b * (norm_sq cj - norm_sq ck) =
      (norm_sq cj - norm_sq ck) := by
    calc a * (norm_sq cj - norm_sq ck) + b * (norm_sq cj - norm_sq ck)
        = (a + b) * (norm_sq cj - norm_sq ck) := by ring
      _ = norm_sq cj - norm_sq ck := by rw [hab, one_mul]
  linarith

end Weft.VoronoiQuantization
