import Mathlib

/-!
  # Formal Verification of TensorTrainKVCacheInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Tensor-Train (TT) KV-cache compression:
  rank-1 factor product bounds, zero-factor annihilation, and TT core
  storage compression relative to dense 3-way KV tensors.
-/

namespace Stratum.Universal.TensorTrainKVCacheInvariants

/-- Mode dimensions `(d₁, d₂, d₃)` and TT ranks `(r₁, r₂)` for a 3-core TT KV tensor. -/
structure TTCoreDims where
  d1 : ℕ
  d2 : ℕ
  d3 : ℕ
  r1 : ℕ
  r2 : ℕ

/-- Uncompressed dense 3-way tensor element count `d₁ * d₂ * d₃`. -/
def denseTensorElems (d : TTCoreDims) : ℕ :=
  d.d1 * d.d2 * d.d3

/-- Compressed Tensor-Train core element count `d₁*r₁ + r₁*d₂*r₂ + r₂*d₃`. -/
def ttStorageElems (d : TTCoreDims) : ℕ :=
  d.d1 * d.r1 + d.r1 * d.d2 * d.r2 + d.r2 * d.d3

/-- Rank-1 3-way tensor reconstruction `u[i] * v[j] * w[k]`. -/
def ttRank1Reconstruct {d1 d2 d3 : ℕ}
    (u : Fin d1 → ℝ) (v : Fin d2 → ℝ) (w : Fin d3 → ℝ)
    (i : Fin d1) (j : Fin d2) (k : Fin d3) : ℝ :=
  u i * v j * w k

/-- Zeroing the first TT factor annihilates the reconstructed tensor entry. -/
theorem ttRank1_zero_factor {d1 d2 d3 : ℕ}
    (v : Fin d2 → ℝ) (w : Fin d3 → ℝ)
    (i : Fin d1) (j : Fin d2) (k : Fin d3) :
    ttRank1Reconstruct (fun _ => 0) v w i j k = 0 := by
  unfold ttRank1Reconstruct
  simp

/-- Absolute value of a rank-1 TT entry factors into `|u[i]| * |v[j]| * |w[k]|`. -/
theorem ttRank1_abs_factor {d1 d2 d3 : ℕ}
    (u : Fin d1 → ℝ) (v : Fin d2 → ℝ) (w : Fin d3 → ℝ)
    (i : Fin d1) (j : Fin d2) (k : Fin d3) :
    |ttRank1Reconstruct u v w i j k| = |u i| * |v j| * |w k| := by
  unfold ttRank1Reconstruct
  rw [abs_mul, abs_mul]

/-- Factor-wise magnitude bounds `A, B, C` imply `|u[i]*v[j]*w[k]| ≤ A * B * C`. -/
theorem ttRank1_bounded {d1 d2 d3 : ℕ}
    (u : Fin d1 → ℝ) (v : Fin d2 → ℝ) (w : Fin d3 → ℝ)
    (A B C : ℝ) (i : Fin d1) (j : Fin d2) (k : Fin d3)
    (hu : |u i| ≤ A) (hv : |v j| ≤ B) (hw : |w k| ≤ C) :
    |ttRank1Reconstruct u v w i j k| ≤ A * B * C := by
  rw [ttRank1_abs_factor]
  have hB : 0 ≤ B := le_trans (abs_nonneg (v j)) hv
  have hAB : |u i| * |v j| ≤ A * B :=
    mul_le_mul hu hv (abs_nonneg (v j)) (le_trans (abs_nonneg (u i)) hu)
  exact mul_le_mul hAB hw (abs_nonneg (w k)) (mul_nonneg (le_trans (abs_nonneg (u i)) hu) hB)

/-- For mode dimensions `d₁, d₂, d₃ ≥ 2`, rank-1 TT storage is at most dense storage. -/
theorem ttStorage_rank1_le_dense (d1 d2 d3 : ℕ)
    (h1 : 2 ≤ d1) (h2 : 2 ≤ d2) (h3 : 2 ≤ d3) :
    ttStorageElems ⟨d1, d2, d3, 1, 1⟩ ≤ denseTensorElems ⟨d1, d2, d3, 1, 1⟩ := by
  unfold ttStorageElems denseTensorElems
  dsimp only
  have h12 : d1 + d2 ≤ d1 * d2 := by nlinarith
  have h12_ge : 4 ≤ d1 * d2 := by nlinarith
  have h123 : d1 * d2 + d3 ≤ d1 * d2 * d3 := by nlinarith
  omega

end Stratum.Universal.TensorTrainKVCacheInvariants
