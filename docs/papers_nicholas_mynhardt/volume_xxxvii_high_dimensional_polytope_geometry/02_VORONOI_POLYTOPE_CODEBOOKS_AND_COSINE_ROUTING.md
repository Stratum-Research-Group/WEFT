# Volume XXXVII: High-Dimensional Polytope Geometry & Lattice Foundation Models
## Chapter 2: Voronoi Polytope Codebooks, Convexity, and Exact Spherical Cosine Routing

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group, Theoretical Physics & Hardware Architecture Division  
**Framework:** WEFT (Wave Equation Field Theory)  
**Status:** Working draft — model-level mathematical and algorithmic proposals; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  
**Epistemic Standard:** WEFT Scientific Thinking Canon (5-Stage Epistemological Trajectory)  

---

### Abstract
Dense feed-forward networks suffer from extreme polysemantic feature superposition because continuous neurons lack discrete geometric boundaries in high dimensions. Partitioning latent space via high-dimensional Voronoi codebooks turns token routing and codebook lookup into exact geometric cell membership. Executing the 5-stage WEFT Scientific Thinking Canon, we prove that every Voronoi cell in $\mathbb{R}^d$ is an intersection of affine half-spaces and hence convex, and show that normalizing codebook anchors to a common hypersphere $\|c_k\|_2^2 = \|c_j\|_2^2$ reduces nearest-neighbor Voronoi quantization identically to fast matrix-multiply maximum cosine routing.

---

### Epistemic Trajectory: The 5-Stage Scientific Canon

#### Stage 1: Initial Empirical Paradox & Foundational Dilemma
1. **Polysemanticity Interference:** Dense MLP weights pack thousands of unrelated concepts into overlapping linear combinations, causing fragile quantization cliffs when weights are perturbed.
2. **Cost of Distance-Based Codebook Lookup:** Evaluating exact $L_2$ distances $\|x - c_k\|_2^2$ across $K$ codebook centroids naively requires $O(K d)$ subtraction-square-accumulate ops rather than hardware-fused inner-product GEMM.

#### Stage 2: Heuristic Hypotheses & Geometric Symmetries
- *Hypothesis A (Unconstrained Multi-Scale Codebooks):* Allow centroids $c_k$ to vary arbitrarily in norm, forcing runtime lookup to track explicit squared-norm correction terms $\tfrac{1}{2}\|c_k\|_2^2$ per codebook entry.
- *Hypothesis B (Spherical Voronoi Polytopes):* Constrain codebook centroids onto a common shell $\|c_k\|_2 = R$, restoring exact symmetry between Euclidean distance minimization and inner-product maximization while guaranteeing convex cell partitions.

#### Stage 3: Rigorous Mathematical Deduction & Field Equations
Using the squared Euclidean polarization identity for $x, c_k, c_j \in \mathbb{R}^d$:
$$\|x - c_k\|_2^2 = \|x\|_2^2 - 2\langle x, c_k \rangle + \|c_k\|_2^2$$
Comparing two cells $c_k$ and $c_j$ immediately isolates the affine half-space boundary:
$$\|x - c_k\|_2^2 \le \|x - c_j\|_2^2 \iff 2\langle x, c_j - c_k \rangle \le \|c_j\|_2^2 - \|c_k\|_2^2$$
Because each pairwise boundary is linear in $x$, any convex combination $z = a u + b v$ ($a, b \ge 0$, $a + b = 1$) of points $u, v$ inside cell $V(c_k)$ remains inside $V(c_k)$, proving **convexity of every Voronoi polytope cell**. On any common sphere $\|c_k\|_2^2 = \|c_j\|_2^2$, the norm difference cancels identically:
$$\|x - c_k\|_2^2 \le \|x - c_j\|_2^2 \iff \langle x, c_j \rangle \le \langle x, c_k \rangle$$

#### Stage 4: Critical Bottlenecks & Hardware / Numerical Friction
1. **Degenerate Ties & Boundary Chattering:** Points lying directly on the hyperplane $2\langle x, c_j - c_k \rangle = \|c_j\|_2^2 - \|c_k\|_2^2$ exhibit discrete switching discontinuities under Straight-Through estimators unless smoothed during training with temperature-annealed Gumbel-Voronoi softmax.
2. **Non-Uniform Centroid Norms:** If post-training scale tuning breaks $\|c_k\|_2 = \|c_j\|_2$, pure dot-product argmax silently misroutes relative to Euclidean nearest-neighbor Voronoi assignment unless the $\tfrac{1}{2}\|c_k\|_2^2$ bias is fused into router logits.

#### Stage 5: Verified Physical Invariants & Lean 4 Certification Anchor
All Voronoi half-space, spherical equivalence, and convexity theorems are formally verified in [`formal/VoronoiDelaunayQuantizationInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/VoronoiDelaunayQuantizationInvariants.lean) (0 `sorry`, `#print axioms` $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$):
1. **`Weft.VoronoiQuantization.dist_sq_expansion`**: $\|x - c\|_2^2 = \|x\|_2^2 - 2\langle x, c\rangle + \|c\|_2^2$.
2. **`Weft.VoronoiQuantization.voronoi_halfspace_characterization`**: Exact affine half-space equivalence.
3. **`Weft.VoronoiQuantization.spherical_voronoi_max_cosine`**: Equivalence to argmax inner product when $\|c_k\|_2^2 = \|c_j\|_2^2$.
4. **`Weft.VoronoiQuantization.voronoi_cell_convex`**: Convexity of every Voronoi polytope region under convex combinations.
