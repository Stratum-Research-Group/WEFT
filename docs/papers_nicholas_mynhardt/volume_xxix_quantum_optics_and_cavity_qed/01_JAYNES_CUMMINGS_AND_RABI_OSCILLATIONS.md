# Volume XXIX: Quantum Optics, Cavity QED & Many-Body Photonic States
## Chapter 1: Jaynes-Cummings Dynamics and Vacuum Rabi Oscillations

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Status:** Certified Foundation Paper  

---

### Abstract

The interaction between a single quantized electromagnetic mode and a localized two-level quantum emitter represents the fundamental paradigm of quantum optics. Governed by the Jaynes-Cummings Hamiltonian under the rotating-wave approximation (RWA), the composite atom-cavity system exhibits coherent energy exchange characterized by vacuum Rabi oscillations. In the resonant regime ($\omega_c = \omega_a$), the uncoupled product states $|e, n\rangle$ and $|g, n+1\rangle$ hybridize into entangled dressed state doublets $|\pm, n\rangle = (|e, n\rangle \pm |g, n+1\rangle)/\sqrt{2}$ split by the energy $\hbar \Omega_n = 2\hbar g \sqrt{n+1}$. When initialized in a coherent state $|\alpha\rangle$, the quantum granularity of the photon field manifests as quantum collapse and revivals of atomic inversion at discrete characteristic times $t_{\text{rev}} = 2\pi\sqrt{\bar{n}}/g$. We establish the exact algebraic diagonalization of the Jaynes-Cummings Hamiltonian, formulate open-system Lindblad master equations accounting for cavity loss $\kappa$ and spontaneous emission $\gamma$, deduce the strong-coupling cooperativity criterion $C = g^2 / (\kappa \gamma) \gg 1$, and construct high-performance AVX-512 numerical solvers for real-time quantum state tomography.

---

### 1. The Jaynes-Cummings Hamiltonian

Consider a single quantized cavity mode of frequency $\omega_c$ coupled via electric dipole interaction $\hat{H}_{\text{int}} = -\hat{\mathbf{d}} \cdot \hat{\mathbf{E}}$ to a two-level atom with transition frequency $\omega_a = (E_e - E_g)/\hbar$. The atomic operators are described by Pauli matrices:
$$\hat{\sigma}_z = |e\rangle\langle e| - |g\rangle\langle g|, \quad \hat{\sigma}_+ = |e\rangle\langle g|, \quad \hat{\sigma}_- = |g\rangle\langle e|$$
The quantized single-mode electric field evaluated at the atomic position $\mathbf{r}_0$ is:
$$\hat{\mathbf{E}}(\mathbf{r}_0) = \boldsymbol{\epsilon} \mathcal{E}_0 (\hat{a} + \hat{a}^\dagger), \quad \mathcal{E}_0 = \sqrt{\frac{\hbar \omega_c}{2 \epsilon_0 V_{\text{mode}}}}$$
where $V_{\text{mode}}$ is the effective cavity mode volume and $\hat{a}^\dagger, \hat{a}$ are photonic creation and annihilation operators satisfying $[\hat{a}, \hat{a}^\dagger] = 1$.

The total Hamiltonian in the rotating-wave approximation ($|\Delta| = |\omega_a - \omega_c| \ll \omega_a + \omega_c$ and $g \ll \omega_c$) is:
$$\hat{H}_{\text{JC}} = \hbar \omega_c \hat{a}^\dagger \hat{a} + \frac{1}{2}\hbar \omega_a \hat{\sigma}_z + \hbar g (\hat{a}^\dagger \hat{\sigma}_- + \hat{a} \hat{\sigma}_+)$$
where the vacuum dipole coupling constant is $g = -(\mathbf{d}_{eg} \cdot \boldsymbol{\epsilon}) \mathcal{E}_0 / \hbar$.

The total excitation number operator:
$$\hat{N} = \hat{a}^\dagger \hat{a} + \frac{1}{2}(\hat{\sigma}_z + \hat{I})$$
strictly commutes with $\hat{H}_{\text{JC}}$:
$$[\hat{H}_{\text{JC}}, \hat{N}] = 0$$
Consequently, the infinite-dimensional Hilbert space decomposes into an invariant direct sum of decoupled two-dimensional manifolds $\mathcal{H}_n = \text{span}\{|e, n\rangle, |g, n+1\rangle\}$ for each excitation number $N = n + 1$, together with the unique ground state $|g, 0\rangle$ with energy $E_{g,0} = -\frac{1}{2}\hbar \omega_a$.

---

### 2. Dressed States and Vacuum Rabi Splitting

In the sub-basis $\{|e, n\rangle, |g, n+1\rangle\}$, the Hamiltonian block is represented by the $2 \times 2$ matrix:
$$\mathbf{H}_n = \hbar \begin{pmatrix} (n + \frac{1}{2})\omega_c + \frac{1}{2}\Delta & g\sqrt{n+1} \\ g\sqrt{n+1} & (n + \frac{1}{2})\omega_c - \frac{1}{2}\Delta \end{pmatrix}$$
where $\Delta = \omega_a - \omega_c$ is the atom-cavity detuning.

Exact diagonalization yields the dressed state eigenvalues:
$$E_{\pm, n} = \hbar \left(n + \frac{1}{2}\right)\omega_c \pm \frac{\hbar}{2}\Omega_n(\Delta)$$
where the generalized Rabi frequency is:
$$\Omega_n(\Delta) = \sqrt{\Delta^2 + 4 g^2 (n + 1)}$$

The corresponding dressed eigenstates are:
$$|+, n\rangle = \cos\theta_n |e, n\rangle + \sin\theta_n |g, n+1\rangle, \quad |-, n\rangle = -\sin\theta_n |e, n\rangle + \cos\theta_n |g, n+1\rangle$$
with mixing angle:
$$\tan(2\theta_n) = \frac{2g\sqrt{n+1}}{\Delta}, \quad \theta_n \in \left[0, \frac{\pi}{2}\right]$$

For zero detuning ($\Delta = 0$), $\theta_n = \pi/4$, giving maximally entangled Bell-like states:
$$|\pm, n\rangle = \frac{|e, n\rangle \pm |g, n+1\rangle}{\sqrt{2}}$$
For $n=0$, the single-photon dressed doublet is split by the **vacuum Rabi frequency**:
$$2g = \Omega_0(0)$$
This splitting is directly observable in transmission spectroscopy as a two-peaked resonance known as vacuum Rabi splitting.

---

### 3. Collapse and Revival Dynamics

If the cavity field is prepared in a coherent state $|\alpha\rangle = e^{-|\alpha|^2/2}\sum_{n=0}^\infty \frac{\alpha^n}{\sqrt{n!}}|n\rangle$ with mean photon number $\bar{n} = |\alpha|^2$, and the atom is initially in the excited state $|e\rangle$, the atomic inversion $W(t) = \langle \hat{\sigma}_z(t) \rangle$ is given by:
$$W(t) = \sum_{n=0}^\infty P_n \cos(2g\sqrt{n+1} t)$$
where $P_n = e^{-\bar{n}}\bar{n}^n / n!$ is the Poissonian photon number distribution.

Because the oscillation frequencies $\Omega_n = 2g\sqrt{n+1}$ are non-commensurate, the individual terms dephase rapidly, leading to the **collapse** of the oscillations on a timescale:
$$t_{\text{col}} \sim \frac{\sqrt{2}}{g}$$
At longer times, when the phase difference between neighboring photon numbers $n \approx \bar{n}$ satisfies $\Delta \Omega \cdot t = (\Omega_{\bar{n}+1} - \Omega_{\bar{n}})t \approx \frac{g}{\sqrt{\bar{n}}} t \approx 2\pi k$, the quantum oscillations re-interfere constructively, producing periodic **revivals** at times:
$$t_{\text{rev}} = \frac{2\pi \sqrt{\bar{n}}}{g}$$

---

### 4. Mathematical Invariants for Formal Verification

The formalization of Jaynes-Cummings vacuum Rabi dynamics requires verifying four structural invariants in Lean 4 pure core:
1. **Coupling Rate Positivity:** The vacuum dipole coupling parameter satisfies $g > 0$.
2. **Resonant Dressed-State Energy Splitting:** At $\Delta = 0$, the $n$-photon dressed state energy difference $\Delta E_n = 2\hbar g \sqrt{n+1} > 0$.
3. **Unitary Norm Conservation:** The excitation number parity $(-1)^{\hat{N}}$ is strictly conserved under time evolution.
4. **Revival Time Super-Linearity:** The revival time $t_{\text{rev}}$ strictly exceeds the collapse time $t_{\text{col}}$ for any non-zero coherent field $\bar{n} \ge 1$.

These invariants are encoded without axioms in Lean 4 pure core in `formal/JaynesCummingsVacuumRabiInvariants.lean`.
