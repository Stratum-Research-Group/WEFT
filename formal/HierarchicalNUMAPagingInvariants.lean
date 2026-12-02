import Mathlib

/-!
  # Formal Verification of HierarchicalNUMAPagingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of hierarchical VRAM/DRAM/NVMe NUMA paging:
  total page conservation under DRAM→VRAM promotion, latency reduction
  monotonicity, and tier-capacity bounds.
-/

namespace Stratum.Universal.HierarchicalNUMAPagingInvariants

/-- Page distribution across VRAM, host DRAM, and NVMe swap tiers. -/
structure NUMAHierarchy where
  vramPages : ℕ
  dramPages : ℕ
  nvmePages : ℕ

/-- Total pages tracked across all three memory tiers. -/
def totalTieredPages (h : NUMAHierarchy) : ℕ :=
  h.vramPages + h.dramPages + h.nvmePages

/-- Weighted access latency across VRAM, DRAM, and NVMe tiers. -/
def tierAccessLatency (h : NUMAHierarchy) (tVram tDram tNvme : ℝ) : ℝ :=
  (h.vramPages : ℝ) * tVram + (h.dramPages : ℝ) * tDram + (h.nvmePages : ℝ) * tNvme

/-- Promote one page from DRAM to VRAM. -/
def promotePage (h : NUMAHierarchy) (_h_dram : 0 < h.dramPages) : NUMAHierarchy where
  vramPages := h.vramPages + 1
  dramPages := h.dramPages - 1
  nvmePages := h.nvmePages

/-- Promoting a page from DRAM to VRAM conserves the total page count. -/
theorem promotePage_conserves_total (h : NUMAHierarchy) (h_dram : 0 < h.dramPages) :
    totalTieredPages (promotePage h h_dram) = totalTieredPages h := by
  unfold totalTieredPages promotePage
  dsimp only
  omega

/-- Promoting a page from DRAM to VRAM reduces or preserves total latency whenever `tVram ≤ tDram`. -/
theorem promotePage_improves_latency (h : NUMAHierarchy) (h_dram : 0 < h.dramPages)
    (tVram tDram tNvme : ℝ) (h_lat : tVram ≤ tDram) :
    tierAccessLatency (promotePage h h_dram) tVram tDram tNvme ≤
      tierAccessLatency h tVram tDram tNvme := by
  unfold tierAccessLatency promotePage
  have hd_ge : 1 ≤ h.dramPages := h_dram
  have h_cast : ((h.dramPages - 1 : ℕ) : ℝ) = (h.dramPages : ℝ) - 1 := by
    rw [Nat.cast_sub hd_ge, Nat.cast_one]
  simp only [Nat.cast_add, Nat.cast_one]
  rw [h_cast]
  linarith

/-- VRAM resident pages never exceed total tiered pages. -/
theorem vram_pages_le_total (h : NUMAHierarchy) :
    h.vramPages ≤ totalTieredPages h := by
  unfold totalTieredPages
  omega

/-- Tiered access latency is non-negative when all per-tier latencies are non-negative. -/
theorem tiered_latency_nonneg (h : NUMAHierarchy) (tVram tDram tNvme : ℝ)
    (hv : 0 ≤ tVram) (hd : 0 ≤ tDram) (hn : 0 ≤ tNvme) :
    0 ≤ tierAccessLatency h tVram tDram tNvme := by
  unfold tierAccessLatency
  positivity

end Stratum.Universal.HierarchicalNUMAPagingInvariants
