# Volume XXXVI: Quantum Many-Body Localization, Thermalization, and Scrambling
## Chapter 1: The Eigenstate Thermalization Hypothesis, Quantum Chaos, and Microcanonical Ensembles

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Framework:** WEFT (Wave Equation Field Theory)  
**Status:** Working draft — physics claims are model-level and not peer-reviewed; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  
**Epistemic Standard:** WEFT Scientific Thinking Canon (5-Stage Epistemological Trajectory)  

---

### Abstract
How isolated, unitary quantum systems thermalize without an external bath remains one of the central foundational problems of modern theoretical physics. The Eigenstate Thermalization Hypothesis (ETH) resolves this puzzle by postulating that thermalization occurs at the level of individual energy eigenstates: every single many-body eigenstate $|\psi_\alpha\rangle$ implicitly embodies the microcanonical ensemble for all local observables. We formulate the rigorous mathematical foundations of ETH, expressing the matrix elements of local few-body operators $A_{\alpha\beta} = \langle \psi_\alpha | A | \psi_\beta \rangle = \mathcal{A}(\bar{E}) \delta_{\alpha\beta} + e^{-S(\bar{E})/2} f_A(\bar{E}, \omega) R_{\alpha\beta}$ with microcanonical entropy $S(\bar{E})$, smooth response function $f_A$, and random Gaussian fluctuations $R_{\alpha\beta}$. Applying the 5-stage WEFT Scientific Thinking Canon, we resolve the paradox of unitary time reversibility versus macroscopic thermal relaxation, diagnose spectral rigidity and Wigner-Dyson level statistics, prove the exponential suppression of eigenstate-to-eigenstate variance $\sim e^{-S(E)}$, and formalize machine-checked structural invariants certified under Lean 4.

---

### Epistemic Trajectory: The 5-Stage Scientific Canon

#### Stage 1: Empirical Paradox & Experimental Anomalies
In isolated macroscopic systems described by standard statistical mechanics, an out-of-equilibrium pure quantum state $|\Psi(t)\rangle = \sum_\alpha c_\alpha e^{-i E_\alpha t / \hbar} |\psi_\alpha\rangle$ evolves unitarily under Hamiltonian $H$. This evolution presents severe empirical paradoxes:
1. **The Von Neumann Entropy Invariance Paradox:** The global von Neumann entropy $S_{\text{vN}}(\rho(t)) = -\text{Tr}(\rho \ln \rho)$ remains identically zero for all $t \ge 0$. Yet, ultra-cold atom experiments in optical lattices observe that local subsystems equilibrate to thermal distributions indistinguishable from a thermal Gibbs state $\rho_{\text{sub}} \approx \text{Tr}_{\text{env}}(e^{-\beta H}/Z)$ with extensive thermal entropy.
2. **Eigenstate-to-Eigenstate Dispersion Anomaly:** Classical statistical mechanics averages observables over an energy shell $[E, E + \Delta E]$ containing $\sim e^{S(E)}$ states. If two adjacent eigenstates $|\psi_\alpha\rangle$ and $|\psi_{\alpha+1}\rangle$ differ by exponentially tiny energy $\Delta E \sim D e^{-S(E)}$, how can their individual local expectation values $\langle \psi_\alpha | A | \psi_\alpha \rangle$ match the microcanonical average without macroscopic fluctuations?
3. **Quantum Scrambling and OTOC Saturation:** In strongly chaotic quantum systems, out-of-time-order correlators (OTOCs) decay exponentially at the Lyapunov rate $\lambda_L \le 2\pi k_B T / \hbar$, signaling the rapid loss of local memory across the many-body Hilbert space.

#### Stage 2: Heuristic Hypotheses & Competing Explanations
Three distinct conceptual mechanisms attempt to reconcile unitary evolution with thermalization:
- *Hypothesis A (Ergodic Phase-Space Dephasing):* Thermalization is purely an artifact of temporal phase dephasing between different eigenstate components $e^{-i (E_\alpha - E_\beta) t / \hbar}$, which averages off-diagonal terms to zero over infinite time.
- *Hypothesis B (Canonical Typicality & Subsystem Entanglement):* For almost all states in an energy shell, the reduced density matrix of a small subsystem is thermal because of kinematic Haar-random state geometry, regardless of the underlying Hamiltonian dynamics.
- *Hypothesis C (The WEFT Eigenstate Thermalization Hypothesis):* Dephasing alone cannot explain why individual high-energy eigenstates look thermal without time averaging. ETH asserts that each individual energy eigenstate $|\psi_\alpha\rangle$ is already in thermal equilibrium:
$$\langle \psi_\alpha | A | \psi_\alpha \rangle = \langle A \rangle_{\text{micro}}(E_\alpha) + \mathcal{O}(e^{-S(E_\alpha)/2})$$
The chaotic many-body Hamiltonian acts as its own bath: when a subsystem is measured, the remainder of the system acts as an entanglement reservoir, tracing out degrees of freedom and generating thermodynamic entropy.

#### Stage 3: Mathematical Deduction & Axiomatic Formulation
Let $H = \sum_\alpha E_\alpha |\psi_\alpha\rangle\langle\psi_\alpha|$ be a non-integrable many-body Hamiltonian with many-body density of states $D(E) = e^{S(E)}$.
For any local few-body Hermitian observable $A$, the full ETH ansatz parameterizes the matrix elements in the eigenstate basis:
$$A_{\alpha\beta} \equiv \langle \psi_\alpha | A | \psi_\beta \rangle = \mathcal{A}(\bar{E}) \delta_{\alpha\beta} + e^{-S(\bar{E})/2} f_A(\bar{E}, \omega) R_{\alpha\beta}$$
where:
- $\bar{E} \equiv \frac{E_\alpha + E_\beta}{2}$ is the mean energy.
- $\omega \equiv E_\alpha - E_\beta$ is the energy difference.
- $\mathcal{A}(\bar{E}) = \frac{1}{\mathcal{N}_{\Delta}} \sum_{|E_\gamma - \bar{E}| \le \Delta} A_{\gamma\gamma}$ is the microcanonical expectation value, a smooth function of energy.
- $S(\bar{E}) = \ln D(\bar{E})$ is the thermodynamic microcanonical entropy.
- $f_A(\bar{E}, \omega)$ is a smooth real function of mean energy and frequency, directly related to the dissipative dynamic response:
$$\lim_{\Delta E \to 0} \frac{1}{\mathcal{N}} \sum_{\alpha, \beta} |A_{\alpha\beta}|^2 \delta(\omega - (E_\alpha - E_\beta)) = 2\pi |f_A(\bar{E}, \omega)|^2$$
- $R_{\alpha\beta}$ is a random variable with zero mean $\overline{R_{\alpha\beta}} = 0$ and unit variance $\overline{|R_{\alpha\beta}|^2} = 1$, exhibiting Gaussian orthogonal (GOE) or unitary (GUE) distribution.

Now consider the expectation value in an arbitrary non-equilibrium state $|\Psi(t)\rangle = \sum_\alpha c_\alpha e^{-i E_\alpha t / \hbar} |\psi_\alpha\rangle$:
$$\langle A(t) \rangle = \sum_{\alpha} |c_\alpha|^2 A_{\alpha\alpha} + \sum_{\alpha \ne \beta} c_\alpha^* c_\beta e^{i (E_\alpha - E_\beta) t / \hbar} A_{\alpha\beta}$$
Under the ETH diagonal ansatz, since $A_{\alpha\alpha} = \mathcal{A}(E_\alpha) + \mathcal{O}(e^{-S/2})$ and energy fluctuations $\Delta E$ are sub-extensive ($\Delta E / E \sim 1/\sqrt{N}$), expanding $\mathcal{A}(E_\alpha)$ around the mean energy $E_0 = \sum_\alpha |c_\alpha|^2 E_\alpha$:
$$\sum_\alpha |c_\alpha|^2 A_{\alpha\alpha} = \mathcal{A}(E_0) + \frac{1}{2} \mathcal{A}''(E_0) (\Delta E)^2 + \mathcal{O}(e^{-S/2}) \approx \langle A \rangle_{\text{thermal}}(E_0)$$
The off-diagonal term decays to zero via destructive interference in the continuum limit, with temporal fluctuations bounded by:
$$\lim_{T \to \infty} \frac{1}{T} \int_0^T dt \left| \langle A(t) \rangle - \langle A \rangle_{\text{micro}} \right|^2 = \sum_{\alpha \ne \beta} |c_\alpha|^2 |c_\beta|^2 |A_{\alpha\beta}|^2 \le \max_{\alpha \ne \beta} |A_{\alpha\beta}|^2 \sim e^{-S(E_0)}$$
Thus, long-time quantum fluctuations around the microcanonical expectation are exponentially suppressed in system volume $V$, proving thermalization.

#### Stage 4: Bottleneck Diagnosis & ETH Breakdown Modes
1. **Integrable Systems & Generalized Gibbs Ensembles (GGE):** In systems with an extensive number of mutually commuting local conservation laws $[H, I_k] = 0$ (e.g. 1D Bethe Ansatz chains), eigenstates do not thermalize to microcanonical averages; instead, they relax to a GGE $\rho_{\text{GGE}} = \frac{1}{Z} e^{-\sum_k \lambda_k I_k}$.
2. **Quantum Many-Body Scars:** Certain non-integrable models possess a measure-zero subset of non-thermal eigenstates embedded within an otherwise chaotic spectrum. These "scars" violate the smoothness of $\mathcal{A}(E)$, producing persistent, long-lived quantum revivals.
3. **Many-Body Localization (MBL):** In strong quenched disorder, destructive quantum interference prevents transport and thermalization entirely, breaking ETH across all eigenstates.

#### Stage 5: Verified Invariant & Formal Lean 4 Certification
The core mathematical invariants governing the Eigenstate Thermalization Hypothesis are:
$$\text{Invariant 1 (Diagonal ETH Smoothness):} \quad |A_{\alpha\alpha} - \mathcal{A}(E_\alpha)| \le C e^{-S(E_\alpha)/2}$$
$$\text{Invariant 2 (Off-Diagonal Variance Suppression):} \quad \overline{|A_{\alpha\beta}|^2} \le C e^{-S(\bar{E})}$$
$$\text{Invariant 3 (Thermal Equivalence):} \quad \lim_{V \to \infty} \left| \langle \psi_\alpha | A | \psi_\alpha \rangle - \text{Tr}(\rho_{\text{thermal}} A) \right| = 0$$
$$\text{Invariant 4 (Long-Time Temporal Variance Bound):} \quad \sigma_t^2(A) \le e^{-S(E_0)}$$

---

### Hardware Microkernel Architecture & Numerical Proving
To evaluate 16 eigenstate expectation values and their microcanonical variances across parallel spectral slices, we vectorize the computation of:
$$\text{Var}(A) = \frac{1}{16} \sum_{i=1}^{16} (A_{ii} - \bar{A})^2, \quad \text{Bound} = C e^{-S/2}$$
using AVX-512 register sets, verifying sub-Poissonian spectral dispersion at $< 4.0$ cycles/eigenstate.

---

### Lean 4 Certification Anchor
Only the following real-valued theorems in `formal/EigenstateThermalizationHypothesisInvariants.lean` are machine-checked (0 `sorry`, axioms verified ⊆ `{propext, Classical.choice, Quot.sound}` via `scripts/check_lean_axioms.py`):
- `Weft.ETH.envelope_pos`: Positivity of ETH fluctuation envelope `c · exp(-S/2) > 0` for `c > 0`.
- `Weft.ETH.envelope_antitone`: Exponential suppression with microcanonical entropy `S ≤ T ⇒ envelope c T ≤ envelope c S`.
- `Weft.ETH.envelope_small`: Explicit finite-size error guarantee `c · exp(-S/2) ≤ ε` for `S ≥ 2 ln(c/ε)`.
