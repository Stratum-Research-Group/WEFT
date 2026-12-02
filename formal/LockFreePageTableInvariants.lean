import Mathlib

/-!
  # Formal Verification of LockFreePageTableInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of KV-cache page table addressing and slot accounting:
  virtual address decomposition, offset bounds, injectivity of `(pageIdx, offset)`
  reconstruction, and lock-free slot occupancy bounds.
-/

namespace Stratum.Universal.LockFreePageTableInvariants

/-- Configuration of a paged KV-cache table with fixed page size and page count. -/
structure PageTableConfig where
  pageSize : ℕ
  numPages : ℕ
  h_pageSize : 0 < pageSize

/-- State of a single physical page-table slot. -/
inductive SlotState
  | free
  | occupied (tokenId : ℕ)
  deriving DecidableEq

/-- Virtual page index corresponding to virtual token address `vaddr`. -/
def virtToPageIdx (cfg : PageTableConfig) (vaddr : ℕ) : ℕ :=
  vaddr / cfg.pageSize

/-- In-page offset corresponding to virtual token address `vaddr`. -/
def virtToOffset (cfg : PageTableConfig) (vaddr : ℕ) : ℕ :=
  vaddr % cfg.pageSize

/-- Reconstruct a linear virtual address from `(pageIdx, offset)`. -/
def reconstructAddr (cfg : PageTableConfig) (pageIdx offset : ℕ) : ℕ :=
  pageIdx * cfg.pageSize + offset

/-- Number of occupied slots in a finite page table of capacity `n`. -/
def activeSlots {n : ℕ} (table : Fin n → SlotState) : ℕ :=
  (Finset.univ.filter fun i => table i ≠ SlotState.free).card

/-- Decomposing `vaddr` into `(pageIdx, offset)` and reconstructing recovers `vaddr`. -/
theorem virt_addr_decomposition (cfg : PageTableConfig) (vaddr : ℕ) :
    reconstructAddr cfg (virtToPageIdx cfg vaddr) (virtToOffset cfg vaddr) = vaddr := by
  unfold reconstructAddr virtToPageIdx virtToOffset
  rw [Nat.mul_comm]
  exact Nat.div_add_mod vaddr cfg.pageSize

/-- Every in-page offset is strictly less than `cfg.pageSize`. -/
theorem virt_offset_in_bounds (cfg : PageTableConfig) (vaddr : ℕ) :
    virtToOffset cfg vaddr < cfg.pageSize :=
  Nat.mod_lt vaddr cfg.h_pageSize

/-- Any virtual address within total table capacity maps to a valid page index `< cfg.numPages`. -/
theorem virt_pageIdx_bounded (cfg : PageTableConfig) (vaddr : ℕ)
    (h_cap : vaddr < cfg.numPages * cfg.pageSize) :
    virtToPageIdx cfg vaddr < cfg.numPages :=
  Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])

/-- Address reconstruction is injective on valid in-page offsets `< cfg.pageSize`. -/
theorem reconstructAddr_injective (cfg : PageTableConfig) {p₁ o₁ p₂ o₂ : ℕ}
    (ho₁ : o₁ < cfg.pageSize) (ho₂ : o₂ < cfg.pageSize)
    (h_eq : reconstructAddr cfg p₁ o₁ = reconstructAddr cfg p₂ o₂) :
    p₁ = p₂ ∧ o₁ = o₂ := by
  unfold reconstructAddr at h_eq
  rw [Nat.mul_comm p₁ cfg.pageSize, Nat.mul_comm p₂ cfg.pageSize] at h_eq
  have h_div := congrArg (· / cfg.pageSize) h_eq
  have h_mod := congrArg (· % cfg.pageSize) h_eq
  simp only [Nat.mul_add_div cfg.h_pageSize, Nat.div_eq_of_lt ho₁, Nat.div_eq_of_lt ho₂,
    Nat.add_zero] at h_div
  simp only [Nat.mul_add_mod, Nat.mod_eq_of_lt ho₁, Nat.mod_eq_of_lt ho₂] at h_mod
  exact ⟨h_div, h_mod⟩

/-- Active occupied slot count never exceeds the physical table capacity `n`. -/
theorem activeSlots_le_capacity {n : ℕ} (table : Fin n → SlotState) :
    activeSlots table ≤ n := by
  unfold activeSlots
  calc
    (Finset.univ.filter fun i : Fin n => table i ≠ SlotState.free).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
    _ = n := Finset.card_fin n

end Stratum.Universal.LockFreePageTableInvariants
