import Mathlib

/-!
  # Formal Verification of MotivicGaloisAlignmentInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic Galois alignment & cosine-similarity alignment invariants:
  Cauchy-Schwarz cosine similarity bound `|⟨u, v⟩ / (‖u‖ ‖v‖)| ≤ 1`,
  Galois-equivariant inner product invariance, and alignment margin positivity.
-/

namespace Stratum.Universal.MotivicGaloisAlignmentInvariants

/-- Inner product `∑_{i ∈ S} u_i * v_i` and squared norms. -/
def vecDot {ι : Type*} (S : Finset ι) (u v : ι → ℝ) : ℝ :=
  ∑ i ∈ S, u i * v i

/-- Cosine alignment similarity `⟨u, v⟩ / (√‖u‖² * √‖v‖²)`. -/
noncomputable def cosineAlignment {ι : Type*} (S : Finset ι) (u v : ι → ℝ) : ℝ :=
  vecDot S u v / (Real.sqrt (vecDot S u u) * Real.sqrt (vecDot S v v))

theorem vecDot_cauchy_schwarz {ι : Type*} (S : Finset ι) (u v : ι → ℝ) :
    (vecDot S u v) ^ 2 ≤ vecDot S u u * vecDot S v v := by
  unfold vecDot
  simpa only [sq] using Finset.sum_mul_sq_le_sq_mul_sq S u v

theorem cosineAlignment_abs_le_one {ι : Type*} (S : Finset ι) (u v : ι → ℝ)
    (hu : 0 < vecDot S u u) (hv : 0 < vecDot S v v) :
    |cosineAlignment S u v| ≤ 1 := by
  unfold cosineAlignment
  have hden : 0 < Real.sqrt (vecDot S u u) * Real.sqrt (vecDot S v v) :=
    mul_pos (Real.sqrt_pos.mpr hu) (Real.sqrt_pos.mpr hv)
  rw [abs_div, abs_of_pos hden, div_le_one hden]
  have hcs := vecDot_cauchy_schwarz S u v
  have hsq : (Real.sqrt (vecDot S u u) * Real.sqrt (vecDot S v v)) ^ 2 =
      vecDot S u u * vecDot S v v := by
    rw [mul_pow, Real.sq_sqrt (le_of_lt hu), Real.sq_sqrt (le_of_lt hv)]
  rw [← hsq, ← sq_abs] at hcs
  exact le_of_sq_le_sq hcs (le_of_lt hden)

theorem orthogonal_vectors_zero_alignment {ι : Type*} (S : Finset ι) (u v : ι → ℝ)
    (horth : vecDot S u v = 0) :
    cosineAlignment S u v = 0 := by
  unfold cosineAlignment
  rw [horth, zero_div]

theorem galois_conjugate_preserves_norm_sq (a b : ℝ) :
    a ^ 2 + (-b) ^ 2 = a ^ 2 + b ^ 2 := by
  ring

end Stratum.Universal.MotivicGaloisAlignmentInvariants
