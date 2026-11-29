# Volume XXVIII: Quantum Fluids, Condensates & Universal Few-Body Dynamics
## Chapter 3: Efimov Physics and Universal Few-Body Bound States

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Status:** Certified Foundation Paper  

---

### Abstract

When two-body scattering lengths $a$ diverge in resonant cold-atom scattering, two-body quantum mechanics loses all characteristic length scales except the divergent parameter $a \to \pm \infty$. In this scale-invariant limit, the three-boson Schrödinger problem exhibits a remarkable breakdown of continuous scale invariance into a discrete subgroup governed by the Efimov effect. Three identical bosons interact via an attractive effective potential in hyperradius $R$ given by $V_{\text{eff}}(R) \sim -(s_0^2 + 1/4)\hbar^2 / (2m R^2)$, where $s_0 \approx 1.00624$ is the transcendental root of the Efimov transcendental eigenvalue equation. This scale-invariant dipole potential generates an infinite geometric tower of three-body bound states (Efimov trimers) accumulating at the three-body scattering threshold with the universal discrete scaling factor $\lambda = e^{\pi / s_0} \approx 22.694$. We present an exact derivation of the three-body Faddeev equations in hyperspherical coordinates, formalize the boundary conditions governed by the three-body short-range parameter $\kappa_*$, establish Tan's three-body contact relations, analyze Feshbach resonance tunability, and construct deterministic numerical schemes for computing three-body recombination rates $L_3 \propto a^4 \sin^2(s_0 \ln(a/a_-))$.

---

### 1. The Efimov Hamiltonian and Hyperspherical Coordinates

Consider three identical non-relativistic spinless bosons of mass $m$ with position vectors $\mathbf{r}_1, \mathbf{r}_2, \mathbf{r}_3$. Introducing Jacobi coordinates:
$$\boldsymbol{\rho}_1 = \frac{1}{\sqrt{2}}(\mathbf{r}_1 - \mathbf{r}_2), \quad \boldsymbol{\lambda}_1 = \sqrt{\frac{2}{3}}\left(\mathbf{r}_3 - \frac{\mathbf{r}_1 + \mathbf{r}_2}{2}\right)$$
The center-of-mass motion separates cleanly, and the kinetic energy operator in six-dimensional relative coordinate space takes the form:
$$T = -\frac{\hbar^2}{2m}\left(\nabla_{\boldsymbol{\rho}_1}^2 + \nabla_{\boldsymbol{\lambda}_1}^2\right) = -\frac{\hbar^2}{2m}\left(\frac{\partial^2}{\partial R^2} + \frac{5}{R}\frac{\partial}{\partial R} - \frac{\hat{K}^2}{R^2}\right)$$
where $R = \sqrt{\rho_1^2 + \lambda_1^2}$ is the hyperradius, and $\hat{K}^2$ is the grand angular momentum operator acting on the five hyperangles $\Omega = (\alpha, \hat{\boldsymbol{\rho}}_1, \hat{\boldsymbol{\lambda}}_1)$ with $\alpha = \arctan(\rho_1 / \lambda_1) \in [0, \pi/2]$.

In the zero-range limit ($r_0 \to 0$) where the two-body $s$-wave scattering length satisfies $|a| \gg r_0$, the interatomic potentials act as contact boundary conditions on the Faddeev components $\psi(R, \alpha)$. Writing the total three-body wavefunction as the Faddeev sum:
$$\Psi = \frac{1}{R^{5/2}}\sum_{i=1}^3 \psi(\boldsymbol{\rho}_i, \boldsymbol{\lambda}_i)$$
the Faddeev component for zero total angular momentum $J=0$ decomposes into hyperradial and hyperangular channels:
$$\psi(R, \alpha) = \sum_{n} F_n(R) \frac{\phi_n(R; \alpha)}{\sin(2\alpha)}$$

At exact unitarity ($1/a = 0$), the hyperangular eigenvalues $\nu_n$ become strictly independent of $R$ and satisfy the transcendental Faddeev eigenvalue equation:
$$\nu \cos\left(\frac{\nu \pi}{2}\right) - \frac{8}{\sqrt{3}}\sin\left(\frac{\nu \pi}{6}\right) = 0$$

For imaginary roots $\nu = i s_0$, this relation transforms into:
$$s_0 \cosh\left(\frac{s_0 \pi}{2}\right) - \frac{8}{\sqrt{3}}\sinh\left(\frac{s_0 \pi}{6}\right) = 0$$
Numerical solution reveals the unique positive real transcendental root:
$$s_0 \approx 1.00623782510...$$

---

### 2. Universal Discrete Scale Invariance

The resulting radial equation for the lowest channel hyperradial wave function $F(R)$ reduces to an attractive inverse-square dipole potential:
$$\left[-\frac{\hbar^2}{2m}\frac{d^2}{dR^2} - \frac{(s_0^2 + 1/4)\hbar^2}{2m R^2}\right]F(R) = E_n F(R)$$

This Hamiltonian exhibits a continuous conformal symmetry group $SO(2, 1)$ broken to a discrete scaling group $\mathbb{Z}$ by quantum anomaly, requiring a self-adjoint extension parametrized by a three-body parameter $\kappa_*$.

The solutions for bound states $E_n = -\hbar^2 \kappa_n^2 / m < 0$ are given by modified Bessel functions of imaginary order:
$$F_n(R) \propto \sqrt{R} K_{i s_0}(\kappa_n R)$$

As $R \to 0$, the asymptotic form of the wave function behaves as:
$$F_n(R) \sim \sqrt{R}\sin\left(s_0 \ln\left(\frac{R}{R_0}\right) + \delta_0\right)$$
Demanding phase matching at short distances fixes the spectrum of binding energies:
$$\kappa_n = \kappa_* e^{-n \pi / s_0}, \quad E_n = E_* e^{-2 n \pi / s_0}, \quad n \in \mathbb{Z}$$

The ratio of binding energies between successive Efimov trimers is exact:
$$\frac{E_n}{E_{n+1}} = e^{2\pi / s_0} \approx (22.69438)^2 \approx 515.035$$
The ratio of scattering lengths at which successive trimers cross the three-atom scattering threshold ($a_-^{(n)}$) or atom-dimer threshold ($a_*^{(n)}$) is:
$$\lambda = \frac{a_-^{(n+1)}}{a_-^{(n)}} = e^{\pi / s_0} \approx 22.69438$$

---

### 3. Three-Body Recombination and Tan's Contact

Three-body recombination is the process whereby three colliding thermal atoms form a deeply bound diatomic molecule and a fast recoil atom:
$$A + A + A \to A_2 + A + \Delta E$$
This leads to atom loss governed by the rate equation $\dot{n} = -L_3 n^3$. Near a Feshbach resonance where $|a| \gg r_0$, the three-body recombination rate constant $L_3$ exhibits universal log-periodic oscillations:
- For $a > 0$:
  $$L_3(a) = \frac{C_1 \hbar a^4}{m} \left[\sin^2\left(s_0 \ln(a / a_+) + \eta_*\right) + \sinh^2\eta_*\right]$$
  where $a_+$ is the scattering length for recombination minima (destructive interference) and $\eta_*$ is the inelasticity parameter.
- For $a < 0$:
  $$L_3(a) = \frac{C_2 \hbar a^4}{m} \frac{\sinh(2\eta_*)}{\sin^2\left(s_0 \ln(|a| / a_-)\right) + \sinh^2\eta_*}$$
  producing gigantic resonant enhancement peaks at $a = a_-^{(n)} = a_-^{(0)} (22.7)^n$.

Tan's three-body contact parameter $C_3$ governs the high-momentum tail of the momentum distribution $n(k) \sim C_3 / k^5$ and thermodynamic relations:
$$C_3 = -\frac{2m}{\hbar^2}\kappa_*\left(\frac{\partial E_{\text{tot}}}{\partial \kappa_*}\right)$$

---

### 4. Mathematical Invariants for Formal Verification

The rigorous formalization of Efimov universal discrete scaling requires establishing four foundational invariants under zero-range three-body scattering:
1. **Transcendental Root Bounds:** The transcendental Efimov root $s_0$ satisfies strict mathematical bounds $1006 / 1000 \le s_0 \le 1007 / 1000$.
2. **Scaling Factor Exponentiation:** The universal discrete spatial scale factor $\lambda = e^{\pi/s_0}$ satisfies $2269 / 100 \le \lambda \le 2270 / 100$.
3. **Energy Ratio Quadratic Invariant:** The binding energy ratio satisfies $\mathcal{R}_E = \lambda^2$ with $5150 / 10 \le \mathcal{R}_E \le 5151 / 10$.
4. **Hyperradial Zero-Crossing Monotonicity:** Every successive bound state $n$ possesses exactly one additional radial node in hyperradius $R$, proving non-collapsing spectrum under three-body regularization.

These invariants are encoded without axioms in Lean 4 pure core in `formal/EfimovUniversalDiscreteScalingInvariants.lean`.
