-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.SWA

/-- Sliding-Window Attention (SWA) active KV window length is bounded above by window `W`. -/
theorem swa_active_tokens_le_window (t W : ℕ) :
    min (t + 1) W ≤ W :=
  min_le_right (t + 1) W

/-- Total SWA KV memory across `L` layers stays bounded by `L * W` independent of sequence length `t`. -/
theorem swa_memory_cap_linear_in_layers (L t W : ℕ) :
    L * min (t + 1) W ≤ L * W :=
  Nat.mul_le_mul_left L (min_le_right (t + 1) W)

end Weft.SWA
