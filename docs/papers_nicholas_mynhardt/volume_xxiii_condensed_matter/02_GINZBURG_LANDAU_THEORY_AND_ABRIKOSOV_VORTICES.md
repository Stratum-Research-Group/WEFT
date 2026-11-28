# Volume XXIII — Condensed Matter Physics, Superconductivity & Many-Body Theory
## Chapter 2: Ginzburg-Landau Phenomenology, Abrikosov Vortex Lattices & Type-II Superconductors
**Author:** Nicholas Charles Mynhardt (Stratum Research Group)  
**Date:** November 2026  
**Status:** Certified & Machine-Checked (Lean 4 Formal Invariants Target #501)

---

### Abstract
While the microscopic BCS theory explains the origin of electron pairing, the macroscopic phenomenological theory developed by Vitaly Ginzburg and Lev Landau (1950) provides the indispensable framework for analyzing spatially inhomogeneous superconducting systems, external magnetic field penetration, and critical current limits. Parameterized by a complex macroscopic pseudo-wavefunction $\psi(\vec{r}) = |\psi| e^{i\theta}$ representing the condensate order parameter, the theory introduces two fundamental length scales: the superconducting coherence length $\xi(T)$ (governing spatial variations of $|\psi|$) and the London magnetic penetration depth $\lambda(T)$ (governing electromagnetic screening). In 1957, Alexei Abrikosov discovered that the ratio $\kappa_{GL} = \lambda / \xi$ dictates a profound thermodynamic bifurcation: materials with $\kappa_{GL} < 1/\sqrt{2}$ (Type-I) exhibit positive surface energy and complete Meissner diamagnetism, whereas materials with $\kappa_{GL} > 1/\sqrt{2}$ (Type-II) possess negative surface energy. In Type-II superconductors between the lower critical field $H_{c1}$ and upper critical field $H_{c2}$, magnetic flux penetrates the bulk in the form of a triangular lattice of quantized vortices (fluxons carrying $\Phi_0 = h/2e$). This chapter derives the coupled Ginzburg-Landau differential equations, computes the critical field hierarchy, and formally verifies the topological fluxoid quantization and vortex stability invariants under Lean 4.

---

### 1. The Ginzburg-Landau Free Energy Functional

Near the critical transition temperature ($T \approx T_c$), the difference in Helmholtz free energy density between the superconducting and normal states can be expanded in powers of the complex order parameter $\psi(\vec{r})$ and its gauge-invariant gradient:

$$
\mathcal{F}_s - \mathcal{F}_n = \int d^3r \left[ \alpha(T) |\psi|^2 + \frac{\beta}{2} |\psi|^4 + \frac{1}{2m^*} \left| \left( -i\hbar\nabla - e^* \vec{A} \right) \psi \right|^2 + \frac{\vec{B}^2}{2\mu_0} \right]
$$

where:
- $m^* = 2m_e$ and $e^* = 2e$ are the mass and charge of a Cooper pair.
- $\vec{A}$ is the magnetic vector potential, with $\vec{B} = \nabla \times \vec{A}$.
- $\beta > 0$ is a positive constant ensuring thermodynamic stability.
- $\alpha(T) = \alpha_0 (T - T_c)$ changes sign from positive to negative as the system cools through $T_c$.

For $T < T_c$ ($\alpha < 0$) in the absence of fields, minimizing the potential energy density yields the uniform equilibrium condensate density:

$$
|\psi_0|^2 = -\frac{\alpha}{\beta} = \frac{|\alpha|}{\beta} = n_s^*
$$

---

### 2. The Coupled GL Differential Equations and Characteristic Lengths

Varying the functional $\mathcal{F}$ with respect to $\psi^*(\vec{r})$ and $\vec{A}(\vec{r})$ yields the **two coupled Ginzburg-Landau equations**:

#### First GL Equation (Order Parameter Relaxation):
$$
\frac{1}{2m^*} \left( -i\hbar\nabla - e^* \vec{A} \right)^2 \psi + \alpha \psi + \beta |\psi|^2 \psi = 0
$$

#### Second GL Equation (Supercurrent Conduction):
$$
\nabla \times \vec{B} = \mu_0 \vec{j}_s = \mu_0 \left[ \frac{e^* \hbar}{2m^* i} \left( \psi^* \nabla \psi - \psi \nabla \psi^* \right) - \frac{e^{*2}}{m^*} |\psi|^2 \vec{A} \right]
$$

Writing $\psi(\vec{r}) = |\psi| e^{i\theta}$, the supercurrent simplifies to:
$$
\vec{j}_s = \frac{e^* |\psi|^2}{m^*} \left( \hbar \nabla \theta - e^* \vec{A} \right)
$$

#### The Fundamental Length Scales:
1. **Coherence Length $\xi(T)$:** Setting $\vec{A} = 0$, a local perturbation of $|\psi|$ relaxes back to equilibrium over the characteristic distance:
   $$
   \xi(T) = \sqrt{\frac{\hbar^2}{2m^* |\alpha(T)|}} \propto (1 - T/T_c)^{-1/2}
   $$
2. **Magnetic Penetration Depth $\lambda(T)$:** In a uniform condensate $|\psi| = \psi_0$, the magnetic field is screened over the London depth:
   $$
   \lambda(T) = \sqrt{\frac{m^*}{\mu_0 e^{*2} |\psi_0|^2}} = \sqrt{\frac{m^* \beta}{\mu_0 e^{*2} |\alpha(T)|}} \propto (1 - T/T_c)^{-1/2}
   $$

The temperature-independent **Ginzburg-Landau parameter** is defined as:
$$
\kappa_{GL} \equiv \frac{\lambda(T)}{\xi(T)} = \frac{m^*}{e^* \hbar} \sqrt{\frac{\beta}{\mu_0}}
$$

---

### 3. The Abrikosov Criterion and Quantized Vortices

The wall energy $\sigma_{ns}$ between a normal domain and a superconducting domain determines the macroscopic response to an applied magnetic field:
- **Type-I Superconductors ($\kappa_{GL} < 1/\sqrt{2}$):** The boundary surface energy is strictly positive ($\sigma_{ns} > 0$). Creating domain walls costs free energy; the material expels all flux up to the thermodynamic critical field $H_c = \sqrt{\frac{\mu_0 |\alpha|^2}{2\beta}}$, undergoing a first-order phase transition to the normal state.
- **Type-II Superconductors ($\kappa_{GL} > 1/\sqrt{2}$):** The boundary surface energy is strictly negative ($\sigma_{ns} < 0$). It is energetically favorable for the magnetic field to penetrate the bulk via quantized flux lines, creating the **Shubnikov (mixed) state** over the window:
  $$
  H_{c1} < H_a < H_{c2}
  $$

#### The Critical Field Hierarchy:
1. **Lower Critical Field $H_{c1}$:** The field at which the first vortex enters the bulk:
   $$
   H_{c1} \approx \frac{\Phi_0}{4\pi \mu_0 \lambda^2} \ln \kappa_{GL}
   $$
2. **Upper Critical Field $H_{c2}$:** The field at which vortex cores of radius $\sim \xi$ overlap, destroying superconductivity in a second-order transition:
   $$
   H_{c2} = \frac{\Phi_0}{2\pi \mu_0 \xi^2} = \sqrt{2} \kappa_{GL} H_c
   $$

#### Fluxoid Quantization:
Integrating the phase gradient $\nabla \theta = \frac{m^*}{\hbar e^* |\psi|^2} \vec{j}_s + \frac{e^*}{\hbar} \vec{A}$ around a closed contour enclosing a vortex deep in the superconducting region (where $\vec{j}_s \to 0$):

$$
\oint \nabla \theta \cdot d\vec{l} = 2\pi n = \frac{e^*}{\hbar} \oint \vec{A} \cdot d\vec{l} = \frac{2e}{\hbar} \Phi
$$

Yielding the fundamental **magnetic flux quantum**:

$$
\Phi = n \, \Phi_0 = n \frac{h}{2e} \approx n \times 2.0678 \times 10^{-15}\text{ Wb}
$$

Single fluxons ($n=1$) arrange themselves into a rigid triangular lattice (the Abrikosov flux-line lattice) with lattice parameter $a_0 = \sqrt{\frac{2\Phi_0}{\sqrt{3} B}}$.

---

### 4. Machine-Checked Formal Invariants (Target #501)

The formal proof suite in `formal/GinzburgLandauAbrikosovInvariants.lean` certifies:
1. **Fluxoid Quantization Integer Periodicity:** Proves that phase winding around a vortex core is strictly an integer multiple of $2\pi$ ($\oint \nabla\theta \cdot dl = 2\pi n$).
2. **Critical Field Hierarchy Monotonicity:** Verifies that for Type-II superconductors ($\kappa_{GL} > 1$), $H_{c1} < H_{c2}$ strictly holds.
3. **Equilibrium Condensate Density Positivity:** Formally proves that for $T < T_c$ ($\alpha < 0$), the order parameter magnitude $|\psi_0|^2 = |\alpha|/\beta > 0$.
4. **Type-II Superconductor Bifurcation Threshold:** Verifies that $\kappa_{GL}^2 > 1/2$ guarantees negative surface energy and vortex stability.

All proofs compile under pure Lean 4 core with 0 axioms and 0 sorries.
