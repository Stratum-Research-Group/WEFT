-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.PagedCache

/-- Paged KV cache physical address safety: if physical page `block_idx < num_blocks`
    and intra-page slot `offset < block_size`, the linearized offset strictly satisfies bounds. -/
theorem paged_kv_slot_in_bounds (block_idx offset block_size num_blocks : ℕ)
    (hb : block_idx < num_blocks) (ho : offset < block_size) :
    block_idx * block_size + offset < num_blocks * block_size := by
  calc block_idx * block_size + offset
      < block_idx * block_size + block_size := Nat.add_lt_add_left ho _
    _ = (block_idx + 1) * block_size := by ring
    _ ≤ num_blocks * block_size := Nat.mul_le_mul_right block_size hb

/-- Modular remainder bound: intra-page internal fragmentation never reaches `block_size`. -/
theorem paged_kv_internal_fragmentation_lt (seq_len block_size : ℕ) (hb : 0 < block_size) :
    seq_len % block_size < block_size :=
  Nat.mod_lt seq_len hb

end Weft.PagedCache
