# Volume XXIV: Topological Matter and Quantum Hall Systems
## Chapter 2: Fractional Quantum Hall Effect and Composite Fermions

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Classification:** Theoretical Condensed Matter Physics / Topological Order / Strongly Correlated Systems  
**Date:** November 2026  

---

### Abstract
We present a rigorous microscopic and topological treatment of the Fractional Quantum Hall Effect (FQHE) within two-dimensional electron gases subjected to extreme perpendicular magnetic fields. Starting from the Coulomb interacting Hamiltonian projected onto the Lowest Landau Level (LLL), we analyze the Laughlin ground-state wavefunctions at fractional filling factors $\nu = 1/m$ (with $m$ odd). We systematically formulate the Jain composite fermion mapping, wherein electron-flux attachment transforms strongly correlated electrons into weakly interacting composite quasiparticles experiencing an effective reduced magnetic field $B^* = B - 2p \phi_0 \rho$. We derive the fractional fractional charge $e^* = e/m$, abelian exchange fractional statistics $\theta = \pi/m$, and demonstrate that the neutral magnetoroton excitation gap remains strictly positive, establishing stability against low-energy thermal and acoustic perturbations.

---

### 1. Lowest Landau Level Projection & Laughlin States
For a 2D electron gas in a high magnetic field $B\hat{z}$, the single-particle kinetic energy is quenched into degenerate Landau levels separated by the cyclotron energy $\hbar \omega_c = \hbar e B / m_e^*$. At filling factor $\nu = 2\pi \ell_B^2 \rho < 1$, where $\ell_B = \sqrt{\hbar / e B}$ is the magnetic length, the physics is governed by the projected Coulomb interaction Hamiltonian:
$$\mathcal{H}_{\text{LLL}} = \mathcal{P}_{\text{LLL}} \left( \sum_{i < j} \frac{e^2}{4\pi \epsilon |\vec{r}_i - \vec{r}_j|} \right) \mathcal{P}_{\text{LLL}}.$$

Laughlin postulated the variational ansatz in the symmetric gauge ($z_i = x_i + i y_i$):
$$\Psi_m(z_1, \dots, z_N) = \prod_{1 \le i < j \le N} (z_i - z_j)^m \exp\left( -\sum_{k=1}^N \frac{|z_k|^2}{4\ell_B^2} \right).$$
Antisymmetry under particle exchange demands that the polynomial power $m$ be an odd integer ($m \in \{1, 3, 5, \dots\}$), establishing fermionic parity.

---

### 2. Fractional Quasiparticles & Anyonic Statistics
Introducing a localized flux quantum at position $w = x_0 + i y_0$ produces an elementary quasihole:
$$\Psi_{\text{qh}}(w; \{z_i\}) = \prod_{i=1}^N (z_i - w) \Psi_m(\{z_i\}).$$
By Berry phase computation around a closed loop enclosing area $\mathcal{A}$, the accumulated phase is:
$$\gamma = \oint \vec{A}_R \cdot d\vec{R} = 2\pi \nu \frac{\Phi}{\phi_0} = 2\pi \left(\frac{1}{m}\right) \frac{B\mathcal{A}}{\phi_0}.$$
This confirms the fractional electric charge:
$$e^* = \frac{e}{m}.$$
Furthermore, the adiabatic exchange of two quasiholes yields a statistical phase factor $\theta = \pi/m$, interpolating between bosonic ($\theta = 0$) and fermionic ($\theta = \pi$) exchange algebras.

---

### 3. Composite Fermion Flux Attachment
Jain's composite fermion theory posits a Chern-Simons gauge transformation attaching an even number $2p$ of magnetic flux quanta $\phi_0 = h/e$ to each electron:
$$\Psi_{\text{CF}}(\{\vec{r}_i\}) = \exp\left( i 2p \sum_{i < j} \arg(\vec{r}_i - \vec{r}_j) \right) \Psi_e(\{\vec{r}_i\}).$$
The composite fermions experience an effective magnetic field:
$$B^* = B - 2p \phi_0 \rho.$$
The fractional filling factor $\nu$ maps to integer filling factor $p$ of composite fermions:
$$\nu = \frac{p}{2p \pm 1},$$
naturally explaining the Jain sequences ($\nu = 1/3, 2/5, 3/7, \dots$).

---

### 4. Magnetoroton Gap and Incompressibility
The single-mode approximation (SMA) computes the neutral collective excitation spectrum (magnetorotons):
$$\Delta(q) = \frac{\bar{f}(q)}{s(q)},$$
where $\bar{f}(q)$ is the projected oscillator strength and $s(q)$ is the projected static structure factor. The deep minimum at $q \approx 1/\ell_B$ (the magnetoroton minimum) remains strictly positive:
$$\Delta_{\text{gap}} = \min_{q} \Delta(q) > 0,$$
guaranteeing incompressibility and zero longitudinal dissipation $\sigma_{xx} \to 0$ as $T \to 0$.

---

### 5. Architectural and Stratum Microkernel Implications
For numerical simulations of quantum Hall states in topological quantum simulators, evaluating projected short-range Haldane pseudopotentials $V_1, V_3$ requires highly efficient AVX-512 vectorization of polynomial Vandermonde factors and Gaussian density kernels.
