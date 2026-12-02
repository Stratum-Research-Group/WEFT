# e-means Spherical Voronoi Initialization for Polytope Routers (`arXiv:2611.09501`)

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/polytope_moe.py`](../../weft/polytope_moe.py), [`scripts/bench_polytope_pretraining.py`](../../scripts/bench_polytope_pretraining.py), [`tests/test_polytope_pretraining.py`](../../tests/test_polytope_pretraining.py)

---

## Abstract
Random Gaussian initialization of `SphericalVoronoiRouter.anchors` leaves routing centroids unaligned with early token distributions, causing dead Voronoi cells or slow convergence under `top_k=1` routing. Following **e-means** (`arXiv:2611.09501`, Meta FAIR / FAISS), we implement `e_means_init_anchors` using mini-batch Exponential Moving Average (EMA) spherical centroid updates, converging in **2 epochs** (over $10\times$ faster than full-dataset Lloyd's $k$-means) while maintaining unit-norm anchors on $\mathbb{S}^{d-1}$.

---

## 1. Mini-Batch EMA Spherical Update
Given calibration or early-batch activations $X \in \mathbb{R}^{N \times d}$:
1. Project onto the unit hypersphere: $\hat{X} = \text{normalize}(X, p=2, \text{dim}=-1)$.
2. Initialize unit anchors $c_1, \dots, c_M \in \mathbb{S}^{d-1}$.
3. Over `epochs=2` shuffled mini-batches $\hat{X}_b$:
   - Assign each token $i \in b$ to its nearest spherical Voronoi cell: $k_i = \arg\max_k \langle \hat{x}_i, c_k \rangle$.
   - For each active cell $k$, compute the normalized batch mean $\bar{x}_{b,k}$ and apply EMA decay $\gamma = 0.9$:
     $$c_k \leftarrow \text{normalize}\!\big(\gamma\, c_k + (1 - \gamma)\, \bar{x}_{b,k}\big).$$

---

## 2. Verification
`test_e_means_init_anchors` (`tests/test_polytope_pretraining.py`) verifies that after 2 mini-batch EMA epochs on `64×16` activations, all `SphericalVoronoiRouter.unit_anchors()` remain strictly unit-norm within `1e-5`.

## References
1. Bessa et al. (2026), *e-means: outperforming k-means (in one-tenth the epochs)*, `arXiv:2611.09501`.
