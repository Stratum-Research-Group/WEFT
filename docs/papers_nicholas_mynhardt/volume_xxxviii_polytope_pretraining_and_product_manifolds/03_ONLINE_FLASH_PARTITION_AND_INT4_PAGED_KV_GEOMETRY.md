# Volume XXXVIII: Polytope-Native Pretraining, Product Manifolds, and Edge-Preserving Inference
## Chapter 3: Online Flash Partition Rescaling and Paged INT4 KV Geometry

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group, Theoretical Physics & Hardware Architecture Division  
**Framework:** WEFT (Wave Equation Field Theory)  
**Status:** Working draft — model-level mathematical and algorithmic proposals; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  
**Epistemic Standard:** WEFT Scientific Thinking Canon (5-Stage Epistemological Trajectory)  

---

### Epistemic Trajectory: The 5-Stage Scientific Canon
- **Stage 1 (Empirical Paradox):** Materializing $O(T^2)$ attention matrices and FP16 KV caches bottlenecks long-context decoding before compute units saturate.
- **Stage 2 (Heuristic Symmetry):** Stream KV tiles via exact online log-sum-exp rescaling (`Weft.FlashAttention`) backed by 2-per-byte nibble-packed paged blocks (`Weft.PagedCache`, `Weft.PagedInt4`).
- **Stage 3 (Mathematical Deduction):** Two disjoint tile partitions with local maxima $m_1, m_2$ merge identically via $\exp(m_1 - m) Z_1 + \exp(m_2 - m) Z_2$, while paged block addresses `block_idx * B + offset` remain strictly bounded below `num_blocks * B`.
- **Stage 4 (Hardware Friction):** Asymmetric INT4 page scales (`z + s * q`) require branchless nibble unpacking in AVX-512 registers.
- **Stage 5 (Lean Certification Anchor):** Grounded in [`formal/real_conjectures/FlashAttentionInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/real_conjectures/FlashAttentionInvariants.lean) (`Weft.FlashAttention.flash_online_lse_exact_merge`), [`formal/real_conjectures/PagedCacheInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/real_conjectures/PagedCacheInvariants.lean) (`Weft.PagedCache.paged_kv_slot_in_bounds`), and [`formal/real_conjectures/PagedInt4Invariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/real_conjectures/PagedInt4Invariants.lean) (`Weft.PagedInt4.paged_int4_byte_footprint`).
