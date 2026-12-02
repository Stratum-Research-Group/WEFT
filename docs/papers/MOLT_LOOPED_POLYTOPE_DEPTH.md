# Mixture-of-Loops Polytope Depth: Parameter-Free Scaling via KV Reuse (`arXiv:2611.34923`)

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/polytope_moe.py`](../../weft/polytope_moe.py), [`tests/test_polytope_pretraining.py`](../../tests/test_polytope_pretraining.py)

---

## Abstract
Weight-quantized edge models (`E8` / `Λ₂₄`) are strictly constrained by memory capacity, limiting layer count $L$. Recurrent-depth ("looped") transformers multiply effective depth by reusing shared weights across $R$ loops, but standard recurrence introduces a sequential dependency where loop $r$ of token $t$ stalls on loop $r-1$ of token $t$. Following **Mixture-of-Loops Transformer (MoLT)** (`arXiv:2611.34923`), we implement `MoLTLoopBlock` in `weft/polytope_moe.py`, combining shared `GroupedTropicalPolytopeMoE` weights with preceding-loop Key-Value (KV) memory concatenation.

---

## 1. Breaking the Looped Sequential Bottleneck
Let $h^{(0)} = x \in \mathbb{R}^{B \times T \times D}$. At loop $r \in \{1, \dots, R\}$:
1. Normalize $h_n = \text{RMSNorm}(h^{(r-1)})$ and project $q^{(r)}, k^{(r)}, v^{(r)}$.
2. Concatenate preceding-loop KV memory with current-loop KV:
   $$K_{\text{all}}^{(r)} = [K^{(r-1)},\, k^{(r)}], \qquad V_{\text{all}}^{(r)} = [V^{(r-1)},\, v^{(r)}].$$
3. Compute scaled dot-product attention over $K_{\text{all}}^{(r)}, V_{\text{all}}^{(r)}$ and apply the shared `GroupedTropicalPolytopeMoE` FFN:
   $$h^{(r)} = h^{(r-1)} + \text{Attn}(q^{(r)}, K_{\text{all}}^{(r)}, V_{\text{all}}^{(r)}) + \text{GroupedTropicalPolytopeMoE}(\text{RMSNorm}(\cdot)).$$

---

## 2. Synergy with WEFT Quantization
Because `q_proj`, `k_proj`, `v_proj`, and `GroupedTropicalPolytopeMoE` are shared across all $R$ loops, a single `E8`/`Λ₂₄`-quantized block delivers $R\times$ effective reasoning depth at $1\times$ `.weft` storage footprint.

## 3. Verification
`test_molt_loop_block` (`tests/test_polytope_pretraining.py`) verifies `(2, 6, 32)` sequence forward passes with `num_loops=2, num_groups=4` (`1 passed in 11.20s`).

## References
1. Zhu et al. (2026), *Mixture-of-Loops Transformer (MoLT)*, `arXiv:2611.34923`.
