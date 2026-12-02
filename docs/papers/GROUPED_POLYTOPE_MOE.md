# Grouped Tropical Polytope MoE: Low-Dimensional Subspace Routing (`arXiv:2611.36205`)

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/polytope_moe.py`](../../weft/polytope_moe.py), [`tests/test_polytope_pretraining.py`](../../tests/test_polytope_pretraining.py), [`scripts/bench_polytope_pretraining.py`](../../scripts/bench_polytope_pretraining.py)

---

## Abstract
Routing tokens in high-dimensional hidden spaces ($\mathbb{R}^{d_{\text{model}}}$ for $d \ge 768$) suffers from two coupled pathologies: (1) inner-product concentration on the unit hypersphere $\mathbb{S}^{d-1}$, which blurs Voronoi cell boundaries, and (2) cross-rank workload imbalance in distributed expert-parallel setups. Motivated by **Grouped Mixture-of-Experts (GMoE)** (`arXiv:2611.36205`), we introduce `GroupedTropicalPolytopeMoE` in `weft/polytope_moe.py`. By partitioning $\mathbb{R}^{d_{\text{model}}}$ into $G$ low-dimensional subspaces aligned with $E_8$ ($8\text{D}$) or $\Lambda_{24}$ ($24\text{D}$) polytope geometry, each group operates an independent `SphericalVoronoiRouter` and dedicated `TropicalPolytopeExpert` pool without cross-rank routing imbalance.

---

## 1. Geometric Motivation: Why Group Dimension Matters
In $d$ dimensions, random unit vectors concentrate around $\langle u, v \rangle = O(1/\sqrt{d})$. When `SphericalVoronoiRouter` routes over the full $d_{\text{model}}$ space, temperature annealing ($\tau: 1.0 \to 0.1$) must overcome narrow logit margins. Partitioning $x \in \mathbb{R}^{B \times d_{\text{model}}}$ into $G$ orthogonal coordinate groups $x^{(1)}, \dots, x^{(G)} \in \mathbb{R}^{B \times d_g}$ ($d_g = d_{\text{model}} / G$) increases angular separability by $\sqrt{G}$ while matching the block structure of WEFT's lattice quantizers ($d_g \in \{8, 16, 24, 32\}$).

---

## 2. Architecture & Formal Tensor Contract
Given input $x \in \mathbb{R}^{\dots \times d_{\text{model}}}$:
1. **Flatten & Partition**: Reshape $x$ to $(-1, d_{\text{model}})$ and split along the feature axis into $G$ chunks $c_g \in \mathbb{R}^{N \times d_g}$.
2. **Independent Group Routing & Tropical Experts**: Each group $g \in \{1, \dots, G\}$ applies its own `TropicalPolytopeMoE(d_model=d_g, d_hidden=d_hidden_per_group, num_experts=experts_per_group, top_k=top_k)`:
   $$y_g = \sum_{k \in \text{TopK}(c_g)} p_{g,k}(c_g) \, W_{\text{out},g,k} \max\!\big(W_{a,g,k} c_g + b_{a,g,k},\; W_{b,g,k} c_g + b_{b,g,k}\big).$$
3. **Concatenate & Project**: Merge $[y_1, \dots, y_G]$ via `out_proj` and reshape back to the original leading dimensions `orig_shape`.

---

## 3. Verification
`test_grouped_tropical_polytope_moe` (`tests/test_polytope_pretraining.py`) and `test_molt_loop_block` verify both 2D `(B, D)` and 3D `(B, T, D)` forward passes with finite outputs.

## References
1. Wang et al. (2026), *Grouped Mixture-of-Experts (GMoE)*, `arXiv:2611.36205`.
2. Zhang, Naitzat & Lim (2018), *Tropical Geometry of Deep Neural Networks*, ICML.
