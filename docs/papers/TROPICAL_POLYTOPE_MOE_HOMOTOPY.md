# Tropical Polytope MoE & Spherical Voronoi Homotopy Routing

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/polytope_moe.py`](../../weft/polytope_moe.py), [`scripts/bench_polytope_pretraining.py`](../../scripts/bench_polytope_pretraining.py), [`formal/TropicalPolytopeInvariants.lean`](../../formal/TropicalPolytopeInvariants.lean), [`formal/PolytopeMoEInvariants.lean`](../../formal/PolytopeMoEInvariants.lean)

---

## Abstract
Standard dense MLPs compute smooth, globally coupled transformations, whereas Mixture-of-Experts (MoE) layers often suffer from discrete routing collapse during early training. We formalize and benchmark **Tropical Polytope MoE** (`TropicalPolytopeMoE`) paired with a temperature-annealed **Spherical Voronoi Router** (`SphericalVoronoiRouter`). Each expert computes a tropical max-plus polyhedral facet $\text{out\_proj}(\max(W_a x, W_b x))$, while homotopy temperature annealing ($\tau: 1.0 \to 0.1$) with load-balancing regularization smoothly transitions routing from soft spherical mixtures to sharp Voronoi cells. Across `dim ∈ {32, 64}` and `top_k ∈ {1, 2, 4}`, `TropicalPolytopeMoE` achieves lower MSE loss than a parameter-matched Dense FP32 GELU MLP (`5.72–5.76` vs `7.33` at `dim=32`; `9.51–9.74` vs `13.60` at `dim=64`).

---

## 1. Tropical Geometry of Maxout Polytope Experts
A piecewise-linear maxout expert $E_k(x) = W_{\text{out}} \max(W_{a,k} x + b_{a,k},\; W_{b,k} x + b_{b,k})$ defines a tropical rational map whose decision regions partition $\mathbb{R}^{d_{\text{model}}}$ into convex polyhedral chambers bounded by hyperplanes $(W_{a,k} - W_{b,k}) x + (b_{a,k} - b_{b,k}) = 0$.

---

## 2. Spherical Voronoi Homotopy Routing & Load Balancing
`SphericalVoronoiRouter` maintains $M$ unit-normalized anchor centroids $c_1, \dots, c_M \in \mathbb{S}^{d-1}$. Given input $x$, routing logits are $z_k(x) = \langle \hat{x}, c_k \rangle / \tau$.
- **Homotopy Schedule**: Annealing $\tau$ linearly from $1.0 \to 0.1$ prevents early dead experts while converging to hard Voronoi cell boundaries.
- **Load-Balancing Loss**: Adding $\mathcal{L}_{\text{bal}} = 0.01 \cdot M \sum_{k=1}^M \bar{p}_k^2$ prevents expert collapse at `top_k=1`.

---

## 3. Empirical Pretraining Benchmark (`scripts/bench_polytope_pretraining.py --sweep`)
| `dim` | `top_k` | Dense FP32 Loss | Polytope MoE Loss |
|---:|---:|---:|---:|
| 32 | 1 | 7.3288 | **5.7182** |
| 32 | 2 | 7.3288 | **5.7477** |
| 32 | 4 | 7.3288 | **5.7630** |
| 64 | 1 | 13.5982 | **9.5071** |
| 64 | 2 | 13.5982 | **9.7062** |
| 64 | 4 | 13.5982 | **9.7389** |

## References
1. Zhang, Naitzat & Lim (2018), *Tropical Geometry of Deep Neural Networks*, ICML.
2. Fedus et al. (2022), *Switch Transformers: Scaling to Trillion Parameter Models*, JMLR.
