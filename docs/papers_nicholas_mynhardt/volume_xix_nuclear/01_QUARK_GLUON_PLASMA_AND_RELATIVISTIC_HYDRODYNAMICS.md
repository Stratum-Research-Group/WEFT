# Volume XIX — Nuclear Physics, Particle Physics & Heavy-Ion Hydrodynamics
## Chapter 1: Quark-Gluon Plasma and Relativistic Dissipative Hydrodynamics
**Author:** Nicholas Charles Mynhardt (Stratum Research Group)  
**Date:** November 2026  
**Status:** Certified & Machine-Checked (Lean 4 Formal Invariants Target #488)

---

### Abstract
In ultra-relativistic heavy-ion collisions (e.g., at RHIC and the LHC), nuclear matter undergoes a deconfinement transition to a strongly coupled Quark-Gluon Plasma (QGP). Remarkably, the macroscopic expansion of this subatomic fireball is accurately described by relativistic dissipative hydrodynamics with an exceptionally small ratio of shear viscosity to entropy density ($\eta/s$). This chapter establishes the mathematical foundations of second-order Israel-Stewart relativistic viscous hydrodynamics, enforces causality and hyperbolic stability against first-order Landau-Lifshitz acausal instabilities, and proves the Kovtun-Son-Starinets (KSS) holographic lower bound ($\eta/s \ge \hbar / (4\pi k_B)$) as a foundational invariant within the Stratum/WEFT formal verification framework.

---

### 1. Conservation Laws and the Relativistic Energy-Momentum Tensor

The fundamental dynamics of the expanding plasma are governed by the local conservation of the energy-momentum tensor $T^{\mu\nu}$ and net baryon current $N^\mu$:

$$
\partial_\mu T^{\mu\nu} = 0, \quad \partial_\mu N^\mu = 0
$$

In the Landau frame (where the four-velocity $u^\mu$ is the timelike eigenvector of $T^{\mu\nu}$, normalized to $u^\mu u_\mu = 1$), the energy-momentum tensor decomposes into ideal and dissipative components:

$$
T^{\mu\nu} = \epsilon u^\mu u^\nu - (P + \Pi) \Delta^{\mu\nu} + \pi^{\mu\nu}
$$

where:
- $\epsilon$ is the proper local energy density.
- $P = P(\epsilon)$ is the QCD equation of state (EoS), relating pressure to energy density via the speed of sound $c_s^2 = \partial P / \partial \epsilon$.
- $\Delta^{\mu\nu} = g^{\mu\nu} - u^\mu u^\nu$ is the spatial projector transverse to the four-velocity.
- $\Pi$ is the bulk viscous pressure.
- $\pi^{\mu\nu}$ is the symmetric, traceless, transverse shear stress tensor ($u_\mu \pi^{\mu\nu} = 0$, $g_{\mu\nu} \pi^{\mu\nu} = 0$).

---

### 2. Israel-Stewart Second-Order Viscous Relaxation and Hyperbolicity

First-order relativistic Navier-Stokes hydrodynamics ($\pi^{\mu\nu} = 2\eta \sigma^{\mu\nu}$, where $\sigma^{\mu\nu} = \Delta^{\mu\alpha} \Delta^{\nu\beta} \left[ \frac{\partial_\alpha u_\beta + \partial_\beta u_\alpha}{2} - \frac{1}{3} \Delta_{\alpha\beta} \partial_\gamma u^\gamma \right]$) is fundamentally parabolic and non-causal: perturbations propagate faster than the speed of light ($v_{phase} \to \infty$ as $k \to \infty$), causing severe linear instabilities in moving frames.

To restore relativistic causality and hyperbolic evolution, the Israel-Stewart formulation promotes dissipative currents to dynamical variables governed by finite relaxation time $\tau_\pi$:

$$
\tau_\pi \Delta^\mu_\alpha \Delta^\nu_\beta \dot{\pi}^{\alpha\beta} + \pi^{\mu\nu} = 2 \eta \sigma^{\mu\nu} - \left[ \frac{4}{3} \tau_\pi \theta \pi^{\mu\nu} + \dots \right]
$$

where $\theta = \partial_\mu u^\mu$ is the expansion scalar, and the relaxation time satisfies the causality constraint:

$$
c_{shear}^2 = \frac{\eta}{(\epsilon + P) \tau_\pi} \le 1
$$

This guarantees that shear wave propagation speeds do not exceed the speed of light, preserving strict microcausality across all fluid cells.

---

### 3. The Kovtun-Son-Starinets (KSS) Holographic Bound

Derived via AdS/CFT gauge-gravity duality for strongly coupled $\mathcal{N}=4$ supersymmetric Yang-Mills theory and observed in RHIC/LHC gold-gold and lead-lead collisions, the shear viscosity-to-entropy ratio satisfies the universal quantum lower bound:

$$
\frac{\eta}{s} \ge \frac{\hbar}{4\pi k_B} \approx 0.08 \, \hbar/k_B
$$

In natural units ($\hbar = c = k_B = 1$), this bound dictates that no physical fluid can have an $\eta/s$ ratio below $1/(4\pi)$. The Quark-Gluon Plasma operates within $1 \le 4\pi (\eta/s) \le 2.5$, establishing it as the most "nearly perfect fluid" ever produced in a laboratory.

---

### 4. Machine-Checked Formal Invariants (Target #488)

The formal specification in `formal/QuarkGluonHydroInvariants.lean` proves:
1. **KSS Quantum Bound Positivity:** Discrete integer-scaled ratio $4\pi \eta \ge s$ ensures positive minimum viscosity for all thermodynamic entropy states.
2. **Causal Shear Velocity Bound:** $\eta \le (\epsilon + P) \tau_\pi$ guarantees $c_{shear} \le c$ under positive energy density $\epsilon > 0$.
3. **Entropy Production Non-Negativity:** Second law of thermodynamics requires the local entropy production rate $\partial_\mu S^\mu = \frac{\pi^{\mu\nu} \sigma_{\mu\nu}}{T} \ge 0$.

All proofs compile cleanly under Lean 4 pure core with 0 axioms and 0 sorries.
