# Volume XXXVIII: Polytope-Native Pretraining, Product Manifolds, and Edge-Preserving Inference
## Chapter 2: Product-Manifold Embeddings and Rotary Norm Isometry

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group, Theoretical Physics & Hardware Architecture Division  
**Framework:** WEFT (Wave Equation Field Theory)  
**Status:** Working draft — model-level mathematical and algorithmic proposals; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  
**Epistemic Standard:** WEFT Scientific Thinking Canon (5-Stage Epistemological Trajectory)  

---

### Epistemic Trajectory: The 5-Stage Scientific Canon
- **Stage 1 (Empirical Paradox):** Flat Euclidean residual spaces need high ambient width to separate hierarchical reasoning trees without crowding angular directions.
- **Stage 2 (Heuristic Symmetry):** Couple hyperspherical RMS normalization (`Weft.PolytopeRMSNorm`) with orthogonal rotary phase embeddings (`Weft.RopePopcount`) and factored manifold heads.
- **Stage 3 (Mathematical Deduction):** Every 2D RoPE plane strictly preserves Euclidean norm, $(x\cos\theta - y\sin\theta)^2 + (x\sin\theta + y\cos\theta)^2 = x^2 + y^2$, while converting absolute positions $\alpha, \beta$ cleanly into exact relative phase $\alpha - \beta$.
- **Stage 4 (Hardware Friction):** Sine/cosine evaluation must keep precision in deep context windows to preserve exact orthogonality against quantized KV pages.
- **Stage 5 (Lean Certification Anchor):** Grounded in [`formal/real_conjectures/RopePopcountInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/real_conjectures/RopePopcountInvariants.lean) (`Weft.RopePopcount.rope_2d_norm_preserved`, `rope_2d_relative_dot`) and [`formal/PolytopeRMSNormInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/PolytopeRMSNormInvariants.lean) (`Weft.PolytopeRMSNorm.rmsnorm_scale_invariance`).
