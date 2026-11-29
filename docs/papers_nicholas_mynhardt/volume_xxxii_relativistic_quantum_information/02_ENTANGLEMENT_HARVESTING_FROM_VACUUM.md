# Volume XXXII: Relativistic Quantum Information and Spacetime Entanglement
## Chapter 2: Entanglement Harvesting from the Quantum Vacuum

**Author:** Nicholas Charles Mynhardt  
*Stratum Research Group, Theoretical Physics & Hardware Architecture Division*  
*Date:* November 2026  

---

### Epistemological Abstract & Scientific Reasoning Chain

One of the most profound realizations of modern quantum field theory in curved spacetimes is that the vacuum state $|0\rangle$ of a relativistic quantum field is not an empty, quiescent void, but rather a massively entangled state across spacelike separated regions. By the Reeh-Schlieder theorem, local operators acting on the vacuum can approximate any state in the global Fock space with arbitrary precision. 

The protocol known as *entanglement harvesting* operationalizes this property: two unentangled, mutually non-interacting quantum probes (such as atoms or Unruh-DeWitt detectors $A$ and $B$) placed at spacelike separation can extract genuine quantum entanglement directly from the field vacuum by interacting locally with the field for a finite duration.

In this paper, we trace the step-by-step physical and mathematical derivation:
1. **Initial Physical Dilemma:** How can two spatially separated quantum detectors become entangled if they never exchange photons or enter each other's causal forward light-cone? Does this violate relativistic causality or no-signaling?
2. **First-Principles Derivation:** We write the total Hamiltonian $\hat{H} = \hat{H}_0 + \hat{H}_{I,A} + \hat{H}_{I,B}$ for two pointlike detectors coupled locally to a scalar field. Using second-order Dyson expansion, we evaluate the joint density matrix $\rho_{AB}$ in the basis $\{|g_A g_B\rangle, |g_A e_B\rangle, |e_A g_B\rangle, |e_A e_B\rangle\}$.
3. **Causal Decoupling and Field Correlations:** We demonstrate that the off-diagonal entanglement-generating term $X$ arises from the time-ordered Feynman propagator $G_F(x_A, x_B)$, while the local noise terms $P_A, P_B$ arise from the Wightman function $W(x_A, x_A')$. Entanglement extraction occurs if and only if $|X| > \sqrt{P_A P_B}$.
4. **Causality and Invariants:** We prove that no superluminal signaling occurs because the reduced single-detector density matrix $\rho_A = \text{Tr}_B(\rho_{AB})$ is completely independent of detector $B$'s parameters whenever the switching functions are spacelike separated.
5. **Hardware Formulation:** We implement an AVX-512 microkernel for batch evaluation of concurrence $\mathcal{C}(\rho_{AB})$ across variable separation distances $L$, and formally certify the non-negativity and causality invariants in Lean 4 pure core.

---

### 1. Two-Detector Model and Interaction Setup

Consider two identical two-level quantum detectors labeled $j \in \{A, B\}$, each with energy gap $\Delta E = \hbar \Omega$ and internal Hilbert space $\mathcal{H}_j = \text{span}\{|g_j\rangle, |e_j\rangle\}$. The free Hamiltonian of the detectors is:
$$
\hat{H}_0 = \frac{\hbar \Omega}{2} \hat{\sigma}_{z,A} + \frac{\hbar \Omega}{2} \hat{\sigma}_{z,B}.
$$
The detectors follow stationary inertial worldlines separated by spatial distance $L = |\mathbf{x}_A - \mathbf{x}_B|$:
$$
x_A^\mu(t) = (c t, \mathbf{0}), \quad x_B^\mu(t) = (c t, L \hat{\mathbf{x}}).
$$
The interaction with a real massless scalar field $\hat{\phi}(x)$ is described by the interaction Hamiltonian:
$$
\hat{H}_I(t) = \lambda_A \chi_A(t) \hat{m}_A(t) \hat{\phi}(x_A(t)) + \lambda_B \chi_B(t) \hat{m}_B(t) \hat{\phi}(x_B(t)),
$$
where $\hat{m}_j(t) = \hat{\sigma}_j^+ e^{i \Omega t} + \hat{\sigma}_j^- e^{-i \Omega t}$, $\lambda_j$ are weak coupling constants, and $\chi_j(t)$ are compact Gaussian or smooth switching profiles of effective duration $\sigma$.

The initial joint state of the system is completely unentangled and in the field vacuum:
$$
|\Psi_0\rangle = |g_A\rangle \otimes |g_B\rangle \otimes |0\rangle \equiv |g_A g_B 0\rangle.
$$

---

### 2. Dyson Perturbative Expansion of the Bipartite Density Matrix

The time-evolution operator in the interaction picture is given by the Dyson series:
$$
\hat{U} = \mathcal{T} \exp\left( -\frac{i}{\hbar} \int_{-\infty}^\infty dt \hat{H}_I(t) \right) = \mathbb{I} + \hat{U}^{(1)} + \hat{U}^{(2)} + \mathcal{O}(\lambda^3),
$$
where:
$$
\hat{U}^{(1)} = -\frac{i}{\hbar} \int_{-\infty}^\infty dt \hat{H}_I(t), \quad \hat{U}^{(2)} = -\frac{1}{\hbar^2} \int_{-\infty}^\infty dt_1 \int_{-\infty}^{t_1} dt_2 \hat{H}_I(t_1) \hat{H}_I(t_2).
$$
Tracing out the field degrees of freedom $\rho_{AB} = \text{Tr}_\phi\left( \hat{U} |\Psi_0\rangle\langle \Psi_0| \hat{U}^\dagger \right)$, the reduced density matrix of the detectors in the ordered basis $\{|g_A g_B\rangle, |g_A e_B\rangle, |e_A g_B\rangle, |e_A e_B\rangle\}$ assumes the characteristic $X$-state form to order $\mathcal{O}(\lambda^2)$:
$$
\rho_{AB} = \begin{pmatrix}
1 - P_A - P_B & 0 & 0 & X^* \\
0 & P_B & 0 & 0 \\
0 & 0 & P_A & 0 \\
X & 0 & 0 & 0
\end{pmatrix} + \mathcal{O}(\lambda^4).
$$

Here, the local transition probabilities $P_j$ represent local vacuum noise (spontaneous excitation due to switching):
$$
P_j = \frac{\lambda_j^2}{\hbar^2} \int_{-\infty}^\infty dt \int_{-\infty}^\infty dt' \chi_j(t) \chi_j(t') e^{-i \Omega (t - t')} W(x_j(t), x_j(t')),
$$
where $W(x, x') = \langle 0 | \hat{\phi}(x) \hat{\phi}(x') | 0 \rangle$ is the Wightman function.

Crucially, the off-diagonal coherence term $X$ captures non-local correlations extracted from the field:
$$
X = -\frac{\lambda_A \lambda_B}{\hbar^2} \int_{-\infty}^\infty dt \int_{-\infty}^t dt' e^{i \Omega (t + t')} \left[ \chi_A(t) \chi_B(t') \langle 0 | \hat{\phi}(x_A(t)) \hat{\phi}(x_B(t')) | 0 \rangle + \chi_B(t) \chi_A(t') \langle 0 | \hat{\phi}(x_B(t)) \hat{\phi}(x_A(t')) | 0 \rangle \right].
$$

---

### 3. Entanglement Measure: Wootters Concurrence

To quantify the harvested bipartite entanglement, we utilize the Wootters concurrence $\mathcal{C}(\rho_{AB})$. For an $X$-state density matrix, the concurrence reduces to the closed-form expression:
$$
\mathcal{C}(\rho_{AB}) = 2 \max\left( 0, |X| - \sqrt{P_A P_B} \right) + \mathcal{O}(\lambda^4).
$$
This establishes the central operational criterion for vacuum entanglement harvesting:
$$
\text{Entanglement Harvested} \iff |X| > \sqrt{P_A P_B}.
$$
- $|X|$ measures the non-local vacuum field correlation sampled by the pair.
- $\sqrt{P_A P_B}$ represents the destructive geometric mean of local quantum noise generated by detector switching.

If the separation distance $L$ is large compared to the interaction duration $c \sigma$, the detectors are strictly spacelike separated throughout the interaction:
$$
\text{supp}(\chi_A) \times \text{supp}(\chi_B) \subset \{ (x_A, x_B) \mid (x_A - x_B)^2 > 0 \}.
$$
Because the field commutator $[\hat{\phi}(x_A), \hat{\phi}(x_B)] = 0$ vanishes identically for all spacelike points by microcausality, neither detector can transmit classical information or energy to the other. Yet, because the anti-commutator $\{\hat{\phi}(x_A), \hat{\phi}(x_B)\} \neq 0$ and the Wightman function do not vanish outside the light cone, the off-diagonal term $X$ remains strictly non-zero. When the switching profile is sufficiently adiabatic or Gaussian with rapid temporal decay, $|X|$ overcomes $\sqrt{P_A P_B}$, yielding strictly positive concurrence $\mathcal{C}(\rho_{AB}) > 0$.

---

### 4. No-Signaling and Causality Invariants

Tracing out detector $B$ from $\rho_{AB}$, we obtain the reduced state of detector $A$:
$$
\rho_A = \text{Tr}_B(\rho_{AB}) = \begin{pmatrix} 1 - P_A & 0 \\ 0 & P_A \end{pmatrix}.
$$
Notice that $\rho_A$ contains zero dependence on:
- The coupling constant $\lambda_B$,
- The switching function $\chi_B(t)$,
- The position $\mathbf{x}_B$,
- The state or energy gap of detector $B$.

Thus, entanglement harvesting completely respects the no-signaling theorem. The detectors do not communicate; rather, they act as localized quantum interferometers that convert pre-existing vacuum entanglement into operational bipartite qubit entanglement.

---

### 5. Invariants for Formal Verification

We identify four fundamental physical invariants for formal verification:
1. **Concurrence Non-Negativity:** The concurrence $\mathcal{C}(\rho_{AB}) \ge 0$ is non-negative for all physical parameters.
2. **Harvesting Threshold Condition:** If $|X| \le \sqrt{P_A P_B}$, the concurrence is identically zero.
3. **No-Signaling Preservation:** The local excitation probability $P_A$ is invariant under arbitrary variations of detector $B$'s parameters.
4. **Distance Decay Upper Bound:** The correlation magnitude $|X(L)|$ decays monotonically with increasing spatial separation $L$.

These invariants are verified cleanly in `formal/EntanglementHarvestingVacuumInvariants.lean`.
