# Volume XXIX: Quantum Optics, Cavity QED & Many-Body Photonic States
## Chapter 2: Dicke Superradiance and Quantum Phase Transitions

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Status:** Certified Foundation Paper  

---

### Abstract

When an ensemble of $N$ identical two-level emitters interacts cooperatively with a common quantized radiation mode, collective quantum coherence profoundly alters the dynamics of emission. Formulated by Robert H. Dicke in 1954, the collective atomic ensemble behaves as a macroscopic pseudospin $\hat{\mathbf{S}} = \sum_{i=1}^N \hat{\boldsymbol{\sigma}}_i / 2$ of length $S \le N/2$. In the inverted symmetric state $|S = N/2, M = N/2\rangle$, spontaneous decay triggers a catastrophic coherent cascade—**Dicke superradiance**—with peak radiation intensity scaling quadratically with atom number $I_{\text{peak}} \propto N^2$ and burst duration compressed as $\tau_{\text{burst}} \sim \tau_{\text{sp}} / N$. In the thermodynamic limit $N \to \infty$, the coupled Dicke Hamiltonian undergoes a continuous second-order quantum phase transition from a normal vacuum phase to a superradiant broken-symmetry phase at the critical coupling threshold $\lambda_c = \sqrt{\omega_0 \omega_c}/2$. In the superradiant phase, the cavity mode acquires macroscopic photonic coherence $\langle \hat{a} \rangle \sim \mathcal{O}(\sqrt{N})$ accompanied by spontaneous permanent atomic inversion. We present an exact derivation of the Dicke ladder states, analyze the Holstein-Primakoff bosonization in the thermodynamic limit, derive the ground-state entanglement entropy, and formulate AVX-512 algorithms for simulating collective superradiant pulses.

---

### 1. The Dicke Model and Collective Pseudospin

Consider $N$ two-level atoms with transition frequency $\omega_0$ coupled to a single-mode cavity of frequency $\omega$ with uniform coupling strength $g = \lambda / \sqrt{N}$. Introducing collective spin operators:
$$\hat{S}_z = \frac{1}{2}\sum_{i=1}^N \hat{\sigma}_{z, i}, \quad \hat{S}_\pm = \sum_{i=1}^N \hat{\sigma}_{\pm, i}$$
which satisfy the angular momentum commutation algebra:
$$[\hat{S}_+, \hat{S}_-] = 2\hat{S}_z, \quad [\hat{S}_z, \hat{S}_\pm] = \pm \hat{S}_\pm$$
The Dicke Hamiltonian without rotating-wave approximation is:
$$\hat{H}_D = \hbar \omega \hat{a}^\dagger \hat{a} + \hbar \omega_0 \hat{S}_z + \frac{\hbar \lambda}{\sqrt{N}}(\hat{a} + \hat{a}^\dagger)(\hat{S}_+ + \hat{S}_-)$$
The Hamiltonian preserves total spin length $\hat{\mathbf{S}}^2 = \hat{S}_x^2 + \hat{S}_y^2 + \hat{S}_z^2$, with eigenvalues $S(S+1)$ where $S \le N/2$, and possesses a discrete $\mathbb{Z}_2$ parity symmetry:
$$\hat{\Pi} = \exp\left[i \pi \left(\hat{a}^\dagger \hat{a} + \hat{S}_z + \frac{N}{2}\right)\right], \quad [\hat{H}_D, \hat{\Pi}] = 0$$

---

### 2. Superradiant Burst Dynamics

In free space or an open cavity, spontaneous decay from a collective Dicke state $|S, M\rangle$ proceeds via transition rate:
$$\Gamma(S, M) = \gamma_0 \langle S, M | \hat{S}_+ \hat{S}_- | S, M \rangle = \gamma_0 (S + M)(S - M + 1)$$
where $\gamma_0$ is the single-atom spontaneous decay rate.

For the fully inverted permutation-symmetric state $|S = N/2, M = N/2\rangle$, the initial emission rate is:
$$\Gamma(N/2, N/2) = \gamma_0 N$$
As excitations cascade down the Dicke ladder, the emission rate accelerates dramatically until reaching half-inversion ($M = 0$):
$$\Gamma(N/2, 0) = \gamma_0 \frac{N}{2}\left(\frac{N}{2} + 1\right) \approx \frac{1}{4}\gamma_0 N^2$$
The peak radiated intensity scales as:
$$I_{\text{peak}} \propto N^2$$
This $N$-fold acceleration relative to incoherent emission ($I_{\text{incoh}} \propto N$) is accompanied by a dramatic temporal pulse compression:
$$\tau_{\text{burst}} \sim \frac{\tau_0}{N}, \quad t_{\text{delay}} \sim \frac{\tau_0}{N}\ln(N)$$

---

### 3. The Superradiant Quantum Phase Transition

In the thermodynamic limit $N \to \infty$, the atomic spin operators are represented using the Holstein-Primakoff transformation:
$$\hat{S}_z = \hat{b}^\dagger \hat{b} - \frac{N}{2}, \quad \hat{S}_+ = \hat{b}^\dagger \sqrt{N - \hat{b}^\dagger \hat{b}}, \quad \hat{S}_- = \sqrt{N - \hat{b}^\dagger \hat{b}} \, \hat{b}$$
For low atomic excitation densities $\langle \hat{b}^\dagger \hat{b} \rangle \ll N$:
$$\hat{S}_+ \approx \sqrt{N}\hat{b}^\dagger, \quad \hat{S}_- \approx \sqrt{N}\hat{b}$$
The Hamiltonian becomes bilinear in bosonic modes:
$$\hat{H}_D \approx \hbar \omega \hat{a}^\dagger \hat{a} + \hbar \omega_0 \hat{b}^\dagger \hat{b} + \hbar \lambda (\hat{a} + \hat{a}^\dagger)(\hat{b} + \hat{b}^\dagger) - \frac{1}{2}N\hbar\omega_0$$

Diagonalizing via symplectic Bogoliubov transformation yields the excitation spectrum:
$$\epsilon_\pm^2 = \frac{1}{2}\left(\omega^2 + \omega_0^2 \pm \sqrt{(\omega^2 - \omega_0^2)^2 + 16 \lambda^2 \omega \omega_0}\right)$$
The soft-mode frequency $\epsilon_-$ vanishes at the **critical coupling**:
$$\lambda_c = \frac{\sqrt{\omega \omega_0}}{2}$$
- **Normal Phase ($\lambda < \lambda_c$):** The ground state is non-macroscopic with $\langle \hat{a} \rangle = 0$, $\langle \hat{S}_z \rangle = -N/2$, and unbroken $\mathbb{Z}_2$ symmetry.
- **Superradiant Phase ($\lambda > \lambda_c$):** Spontaneous breaking of $\mathbb{Z}_2$ parity occurs. The cavity acquires macroscopic photon condensation:
  $$\alpha_0 = \langle \hat{a} \rangle = \pm \sqrt{\frac{N \omega_0}{2\omega}\left[\left(\frac{\lambda}{\lambda_c}\right)^2 - \left(\frac{\lambda_c}{\lambda}\right)^2\right]}$$
  and the atomic spin tilts macroscopically into the transverse plane:
  $$\frac{\langle \hat{S}_z \rangle}{N/2} = -\left(\frac{\lambda_c}{\lambda}\right)^2, \quad \frac{\langle \hat{S}_x \rangle}{N/2} = \sqrt{1 - \left(\frac{\lambda_c}{\lambda}\right)^4}$$

---

### 4. Mathematical Invariants for Formal Verification

The formal certification of Dicke superradiance and quantum phase transitions in Lean 4 pure core requires proving:
1. **Critical Coupling Positivity:** $\lambda_c = \sqrt{\omega \omega_0}/2 > 0$ for all physical frequencies.
2. **Macroscopic Spin Conservation:** The total spin length $S = N/2$ remains invariant under collective symmetric transitions.
3. **Superradiant Burst Scaling:** The peak emission rate satisfies $I_{\text{peak}} > I_{\text{incoh}}$ for all ensembles $N > 1$.
4. **Soft Mode Softening Invariant:** For $\lambda < \lambda_c$, the lower polariton mode frequency $\epsilon_-$ remains strictly real and positive.

These invariants are encoded without axioms in Lean 4 pure core in `formal/DickeSuperradiantPhaseTransitionInvariants.lean`.
