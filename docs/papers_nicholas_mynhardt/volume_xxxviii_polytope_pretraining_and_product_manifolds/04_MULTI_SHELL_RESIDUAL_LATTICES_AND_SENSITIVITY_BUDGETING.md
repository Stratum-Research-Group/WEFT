# Volume XXXVIII: Polytope-Native Pretraining, Product Manifolds, and Edge-Preserving Inference
## Chapter 4: Multi-Shell Residual Lattices, Sensitivity Allocation, and Closed-Form Self-Repair

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group, Theoretical Physics & Hardware Architecture Division  
**Framework:** WEFT (Wave Equation Field Theory)  
**Status:** Working draft — model-level mathematical and algorithmic proposals; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  
**Epistemic Standard:** WEFT Scientific Thinking Canon (5-Stage Epistemological Trajectory)  

---

### Epistemic Trajectory: The 5-Stage Scientific Canon
- **Stage 1 (Empirical Paradox):** Uniform low-rank quantization allocates identical bit budgets to insensitive layers and bottlenecks while failing to track closed-form residual output alignment.
- **Stage 2 (Heuristic Symmetry):** Allocate discrete ranks `{32, 64, 128, 256}` greedily by output-error drop per bit (`weft/sensitivity_allocator.py`) and refine residual directions with closed-form row projection (`Weft.SelfRepair`).
- **Stage 3 (Mathematical Deduction):** Along aligned residual step $\gamma^* = \langle r, u\rangle / \|u\|_2^2$, squared output residual strictly contracts by $\|r - \gamma^* u\|_2^2 = \|r\|_2^2 - \langle r, u\rangle^2 / \|u\|_2^2 \le \|r\|_2^2$.
- **Stage 4 (Hardware Friction):** Iterative refits must strictly verify norm ratios inside $[0.2, 2.0]$ (`weft/converter.py`) so scales remain self-consistent with stored bitboards.
- **Stage 5 (Lean Certification Anchor):** Grounded in [`formal/real_conjectures/SelfRepairInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/real_conjectures/SelfRepairInvariants.lean) (`Weft.SelfRepair.self_repair_optimal_step_contraction`) and [`formal/LatticeQuantizationInvariants.lean`](file:///home/akarta/Projects/0.WiP/Weft/formal/LatticeQuantizationInvariants.lean) (`Weft.LatticeQuantization.e8_vs_hypercube_distortion_gain`).
