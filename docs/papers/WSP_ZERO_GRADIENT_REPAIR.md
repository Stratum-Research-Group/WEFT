# Weight-Space Programming (WSP): Zero-Gradient Fault Localization & Repair in `.weft`

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/wsp_audit.py`](../../weft/wsp_audit.py), [`tests/test_wsp_fault_repair.py`](../../tests/test_wsp_fault_repair.py), [`formal/WeightSpaceProgrammingInvariants.lean`](../../formal/WeightSpaceProgrammingInvariants.lean)

---

## Abstract
Recent benchmarks in **Weight-Space Programming (WSP)**—including *WeightBench* (`arXiv:2611.18553`), *WSP for Vision Language Model Repair* (`arXiv:2611.23615`), and *Bench the Weights* (`arXiv:2611.37936`)—demonstrate that coding agents can inspect, localize, and repair injected faults in neural network weights without gradient descent. Because `.weft` containers decouple discrete lattice codes (`q_int8` / `packed_int4`) from continuous scale manifolds (`block_scale`, `scale_h`, `scale_g`), WEFT is uniquely suited for deterministic WSP diagnostics. We implement `weft/wsp_audit.py` (with CLI `python -m weft.wsp_audit`), a zero-gradient fault detector/repairer and `TropicalPolytopeMoE` dead-facet scanner, backed by formal Lean 4 / Mathlib stability proofs.

---

## 1. Structural Advantage of `.weft` for Weight-Space Programming
In monolithic FP16/BF16 checkpoints, a corrupted weight entry blends into millions of unstructured floating-point parameters. By contrast, a `.weft` layer separates:
1. **Discrete Polytope Coordinates** (`q_int8` or `packed_int4`): bounded integer lattice indices.
2. **Continuous Scale Manifolds** (`block_scale`, `scale_h`, `scale_g`): strictly positive, bounded scalars.

Any NaN, Inf, non-positive ($\le 0$), or extreme spike ($> \tau_{\max}$) in the scale manifold is immediately identifiable as a structural fault without running a training loop.

---

## 2. Zero-Gradient Audit & Repair Primitives (`weft/wsp_audit.py`)
1. **`audit_weft_container(container, max_scale=100.0)`**: Scans every `e8_layers` entry (`e8_polytope`, `e8_incoherent`, `leech24_polytope`) for `NaN`, `Inf`, `<= 0`, and `|s| > max_scale` across `block_scale`, `scale_h`, and `scale_g`.
2. **`repair_weft_container(container, max_scale=100.0)`**: Replaces corrupted scale entries in-place with the clipped median of healthy neighbor entries ($\text{clip}(\text{median}(s_{\text{good}}), 10^{-4}, \tau_{\max})$), preserving original buffer dtype.
3. **`audit_polytope_moe_dead_facets(moe, tol=1e-6)`**: Detects collapsed `TropicalPolytopeMoE` experts whose `facet_a` or `facet_b` max-norm fell below `tol`.
4. **CLI (`python -m weft.wsp_audit <file.weft> [--repair]`)**: Enables automated CI/CD or agentic weight-space inspection and patching.

---

## 3. Formal Lean 4 Grounding (`formal/WeightSpaceProgrammingInvariants.lean`)
We formalize two foundational WSP invariants in Lean 4 + Mathlib:
- `wsp_scale_clamp_bounds`: Proves $\text{lo} \le \max(\text{lo}, \min(\text{hi}, s)) \le \text{hi}$ for all $s, \text{lo} \le \text{hi} \in \mathbb{R}$.
- `wsp_perturbation_output_bound`: Proves $|(w' - w) x| \le \varepsilon M$ whenever $|w' - w| \le \varepsilon$ and $|x| \le M$, bounding downstream activation drift under surgical weight-space edits.

---

## 4. Verification
`tests/test_wsp_fault_repair.py` injects `NaN`, `0.0`, and `1e4` scale faults into an `IncoherentE8Linear` `.weft` container and a collapsed `facet_a` into `TropicalPolytopeMoE`, verifying 100% fault detection, zero-gradient repair, and finite post-repair inference.

## References
1. Marasini, Khadka & Rahimi (2026), *WeightBench: Evaluating Language Models as Weight-Space Programmers*, `arXiv:2611.18553`.
2. Aluguvelly (2026), *Weight Space Programming for Vision Language Model Repair*, `arXiv:2611.23615`.
3. Faro et al. (2026), *Bench the Weights: Can AI Agents Debug Neural Networks?*, `arXiv:2611.37936`.
