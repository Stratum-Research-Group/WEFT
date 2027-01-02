# Volume XXXVIII: Polytope-Native Pretraining, Product Manifolds, and Edge-Preserving Inference
## Chapter 1: Polytope-Native Pretraining via Temperature-Annealed Gumbel-Voronoi Homotopy

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group, Theoretical Physics & Hardware Architecture Division  
**Framework:** WEFT (Wave Equation Field Theory)  
**Status:** Working draft — model-level mathematical and algorithmic proposals; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  
**Epistemic Standard:** WEFT Scientific Thinking Canon (5-Stage Epistemological Trajectory)  

---

### Epistemic Trajectory: The 5-Stage Scientific Canon
- **Stage 1 (Empirical Paradox):** Post-hoc binarization/quantization crushes unconstrained FP16 representations onto vertices the optimizer never adapted to, creating sudden perplexity jumps even at moderate BPW.
- **Stage 2 (Heuristic Symmetry):** Initialize weights/routers continuously inside convex Voronoi polytope hulls (`Weft.VoronoiQuantization`) using Gumbel-Softmax (`Weft.Softmax`) and anneal temperature $\tau \to 0$ so representations are *born* on polytope vertices.
- **Stage 3 (Mathematical Deduction):** By simplex normalization ($\sum_i \text{softmax}(z)_i = 1$) and shift invariance ($\text{softmax}(z + c) = \text{softmax}(z)$), convex combinations inside any Voronoi cell remain inside the half-space intersection until $\tau \to 0$ snaps to an exact vertex.
- **Stage 4 (Hardware Friction):** Low-$\tau$ gradients vanish unless combined with Straight-Through / RMS-normalized scale anchoring (`scale_h`, `scale_l`, `scale_g` in `weft/distill_subbit.py`).
- **Stage 5 (Lean Certification Anchor):** Grounded in [`formal/VoronoiDelaunayQuantizationInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/VoronoiDelaunayQuantizationInvariants.lean) (`Weft.VoronoiQuantization.voronoi_cell_convex`, `spherical_voronoi_max_cosine`) and [`formal/real_conjectures/SoftmaxInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/real_conjectures/SoftmaxInvariants.lean) (`Weft.Softmax.softmax_shift_invariant`).
