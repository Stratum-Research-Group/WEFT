-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.RopePopcount

/-- Exact 2D Rotary Position Embedding (RoPE) orthogonal norm preservation:
    rotating `(x, y)` by angle `θ` preserves Euclidean squared magnitude identically. -/
theorem rope_2d_norm_preserved (x y θ : ℝ) :
    (x * Real.cos θ - y * Real.sin θ) ^ 2 + (x * Real.sin θ + y * Real.cos θ) ^ 2 =
      x ^ 2 + y ^ 2 := by
  have hsc : Real.sin θ ^ 2 + Real.cos θ ^ 2 = 1 := Real.sin_sq_add_cos_sq θ
  calc (x * Real.cos θ - y * Real.sin θ) ^ 2 + (x * Real.sin θ + y * Real.cos θ) ^ 2
      = (x ^ 2 + y ^ 2) * (Real.sin θ ^ 2 + Real.cos θ ^ 2) := by ring
    _ = x ^ 2 + y ^ 2 := by rw [hsc, mul_one]

/-- Relative positional inner-product invariance of 2D RoPE:
    rotating `q` by `α` and `k` by `β` produces the same dot product as rotating `q` by `α - β` against `k`. -/
theorem rope_2d_relative_dot (qx qy kx ky α β : ℝ) :
    (qx * Real.cos α - qy * Real.sin α) * (kx * Real.cos β - ky * Real.sin β) +
      (qx * Real.sin α + qy * Real.cos α) * (kx * Real.sin β + ky * Real.cos β) =
    (qx * Real.cos (α - β) - qy * Real.sin (α - β)) * kx +
      (qx * Real.sin (α - β) + qy * Real.cos (α - β)) * ky := by
  rw [Real.cos_sub, Real.sin_sub]
  ring

end Weft.RopePopcount
