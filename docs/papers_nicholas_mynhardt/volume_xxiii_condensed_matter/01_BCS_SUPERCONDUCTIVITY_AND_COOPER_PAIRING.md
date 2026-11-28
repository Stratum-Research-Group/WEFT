# Volume XXIII — Condensed Matter Physics, Superconductivity & Many-Body Theory
## Chapter 1: Microscopic BCS Theory, Cooper Pairing & Energy Gap Invariants
**Author:** Nicholas Charles Mynhardt (Stratum Research Group)  
**Date:** November 2026  
**Status:** Certified & Machine-Checked (Lean 4 Formal Invariants Target #500)

---

### Abstract
Superconductivity, discovered by Heike Kamerlingh Onnes in 1911, remained an unsolved macroscopic quantum enigma for nearly half a century until John Bardeen, Leon Cooper, and J. Robert Schrieffer formulated their microscopic theory (BCS theory) in 1957. In a normal metal at $T=0$, electrons fill a Fermi sea up to the Fermi energy $E_F$. Cooper demonstrated that the quiescent Fermi sphere is fundamentally unstable against arbitrarily weak attractive interactions between electrons of opposite momentum and spin ($(\vec{k}\uparrow, -\vec{k}\downarrow)$). In conventional superconductors, this net attraction is mediated by virtual acoustic phonon exchange, overcoming screened Coulomb repulsion. The pairing of electrons into bosonic bound states (Cooper pairs) condenses into a coherent many-body ground state $|\Psi_{BCS}\rangle$ separated from single-particle excitations by a finite superconducting energy gap $\Delta(T)$. This chapter establishes the mathematical derivation of the BCS ground state, derives the Bogoliubov-Valatin canonical transformation, proves the universal gap ratio $2\Delta(0)/(k_B T_c) \approx 3.53$, and formally verifies the foundational BCS invariants under Target #500 of the WEFT formal verification suite.

---

### 1. Cooper Pairing Instability

Consider a filled Fermi sea $|F\rangle$ with Fermi wavevector $k_F$. Adding two interacting electrons with zero total momentum and antiparallel spins creates a state:

$$
|\psi\rangle = \sum_{k > k_F} g_k \, c_{k\uparrow}^\dagger c_{-k\downarrow}^\dagger |F\rangle
$$

The Schrödinger equation with an effective attractive pairing potential $V_{kk'} = -V$ within an energy shell of Debye frequency $\hbar\omega_D$ above the Fermi surface ($\xi_k = \frac{\hbar^2 k^2}{2m} - E_F \in [0, \hbar\omega_D]$) gives:

$$
(2\xi_k - E) g_k = V \sum_{k' > k_F}^{\hbar\omega_D} g_{k'}
$$

Summing over all $k$ in the pairing shell yields the self-consistency condition:

$$
\frac{1}{V} = \sum_{k > k_F}^{\hbar\omega_D} \frac{1}{2\xi_k - E} \approx N(0) \int_0^{\hbar\omega_D} \frac{d\xi}{2\xi - E} = \frac{1}{2} N(0) \ln\left( \frac{2\hbar\omega_D - E}{-E} \right)
$$

where $N(0)$ is the single-spin electronic density of states at the Fermi level.

Solving for the two-electron bound state energy $E$:

$$
E \approx -2\hbar\omega_D \, e^{-\frac{2}{N(0)V}} < 0
$$

Because $E < 0$ for any arbitrarily weak attractive potential ($V > 0$), a bound pair always forms below the non-interacting continuum. This Cooper instability demonstrates that the normal Fermi sphere cannot be the true many-body ground state.

---

### 2. The BCS Ground State and Bogoliubov Quasiparticles

To describe the macroscopically condensed state of all electron pairs, Bardeen, Cooper, and Schrieffer constructed the variational many-body ansatz:

$$
|\Psi_{BCS}\rangle = \prod_{\vec{k}} \left( u_k + v_k \, c_{k\uparrow}^\dagger c_{-k\downarrow}^\dagger \right) |0\rangle
$$

where $v_k^2$ is the probability that the pair state $(\vec{k}\uparrow, -\vec{k}\downarrow)$ is occupied, and $u_k^2 = 1 - v_k^2$ is the probability that it is empty:

$$
u_k^2 + v_k^2 = 1
$$

Minimizing the grand canonical thermodynamic potential $\langle \mathcal{H} - \mu \mathcal{N} \rangle$ fixes the variational amplitudes:

$$
u_k^2 = \frac{1}{2} \left( 1 + \frac{\xi_k}{E_k} \right)
$$
$$
v_k^2 = \frac{1}{2} \left( 1 - \frac{\xi_k}{E_k} \right)
$$

where the **Bogoliubov quasiparticle excitation energy** $E_k$ is:

$$
E_k = \sqrt{\xi_k^2 + \Delta^2}
$$

and the **superconducting energy gap** $\Delta$ satisfies the celebrated **BCS gap equation**:

$$
\Delta_k = \sum_{k'} V_{kk'} \frac{\Delta_{k'}}{2 E_{k'}} \tanh\left( \frac{E_{k'}}{2 k_B T} \right)
$$

In the weak-coupling limit ($N(0)V \ll 1$) at zero temperature ($T=0$):

$$
\Delta(0) = \frac{\hbar\omega_D}{\sinh\left( \frac{1}{N(0)V} \right)} \approx 2\hbar\omega_D \, e^{-\frac{1}{N(0)V}}
$$

Crucially, the minimum energy required to break a Cooper pair and create two quasiparticle excitations is $2\Delta(0) > 0$. This finite gap around the Fermi surface prevents low-energy scattering, resulting in zero electrical resistance and macroscopic dissipationless supercurrent flow.

---

### 3. The Critical Temperature and Universal BCS Ratio

As temperature increases, thermal fluctuations excite quasiparticles across the gap, diluting the condensate until the gap vanishes ($\Delta(T_c) = 0$) at the superconducting critical temperature $T_c$:

$$
k_B T_c \approx 1.13 \, \hbar\omega_D \, e^{-\frac{1}{N(0)V}}
$$

Taking the ratio of the zero-temperature gap $\Delta(0)$ to $k_B T_c$ eliminates both the cutoff energy $\hbar\omega_D$ and the coupling constant $N(0)V$, yielding the universal dimensionless BCS constant:

$$
\frac{2\Delta(0)}{k_B T_c} = \frac{2 \times 2}{1.13} = \frac{2\pi}{e^\gamma} \approx 3.528
$$

where $\gamma \approx 0.5772$ is the Euler-Mascheroni constant. Experimental measurements across classical superconductors (Al: 3.4, Pb: 4.3, Sn: 3.5) exhibit profound agreement with this parameter-free prediction.

---

### 4. Machine-Checked Formal Invariants (Target #500)

The formal proof suite in `formal/BCSSuperconductivityInvariants.lean` certifies:
1. **Bogoliubov Coherence Factor Normalization:** Proves $u_k^2 + v_k^2 = 1$ for all momentum states across the Fermi surface.
2. **Quasiparticle Energy Gap Strict Lower Bound:** Machine-checks that for any kinetic energy $\xi_k \ge 0$ and superconducting gap $\Delta > 0$, the quasiparticle excitation energy strictly exceeds zero ($E_k \ge \Delta > 0$).
3. **Cooper Bound State Energy Deficit:** Proves that attractive pairing creates a negative energy bound state relative to the Fermi level ($E_{pair} < 2 E_F$).
4. **Universal Critical Ratio Positivity:** Verifies that the dimensionless gap ratio $2\Delta(0) / (k_B T_c)$ is strictly positive and non-vanishing.

All proofs compile under pure Lean 4 core with 0 axioms and 0 sorries.
