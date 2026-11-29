# Volume XXVII: Quantum Fluids and Superfluid Hydrodynamics
## Chapter 1: Quantum Hydrodynamics, Superfluid Helium-4, and Quantized Vortices

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Classification:** Theoretical Condensed Matter Physics / Quantum Fluids / Superfluid Hydrodynamics  
**Date:** November 2026  

---

### Abstract
We present a rigorous macroscopic and microscopic formulation of quantum hydrodynamics and superfluidity in liquid $^4\text{He}$ below the lambda transition temperature $T_\lambda = 2.17\text{ K}$. Starting from the complex scalar macroscopic condensate wave function $\Psi(\vec{r}, t) = \sqrt{\rho_s(\vec{r}, t)} e^{i\theta(\vec{r}, t)}$, we establish the Tisza-Landau two-fluid phenomenological model where the total fluid density decomposes into normal and superfluid components ($\rho = \rho_n + \rho_s$). We derive the irrotational condition $\vec{\nabla} \times \vec{v}_s = 0$ governing the superfluid velocity field $\vec{v}_s = \frac{\hbar}{m_4} \vec{\nabla}\theta$. From single-valuedness of the wave function along closed physical contours, we prove the Onsager-Feynman circulation quantization $\oint \vec{v}_s \cdot d\vec{r} = n \kappa_0 = n \frac{h}{m_4}$ ($n \in \mathbb{Z}$). By solving the non-linear Gross-Pitaevskii equation in cylindrical coordinates, we determine the microscopic core structure of quantized vortex lines, showing that the superfluid density vanishes quadratically at the vortex axis on the scale of the coherence (healing) length $\xi = \hbar / \sqrt{2 m_4 g \rho_0} \approx 1\text{ Å}$.

---

### 1. Macroscopic Condensate Wavefunction & Superfluid Velocity
Below $T_\lambda$, Bose-Einstein condensation establishes off-diagonal long-range order (ODLRO) in the single-particle density matrix $\lim_{|\vec{r}-\vec{r}'| \to \infty} \langle \hat{\psi}^\dagger(\vec{r}) \hat{\psi}(\vec{r}') \rangle = \Psi^*(\vec{r}) \Psi(\vec{r}')$. The macroscopic wave function can be expressed in Madelung polar form:
$$\Psi(\vec{r}, t) = \sqrt{\rho_s(\vec{r}, t)} e^{i\theta(\vec{r}, t)},$$
where $\rho_s$ is the superfluid number density and $\theta$ is the macroscopic quantum phase.
The probability current density $\vec{j}_s = \frac{\hbar}{2 m_4 i} (\Psi^* \vec{\nabla}\Psi - \Psi \vec{\nabla}\Psi^*) = \rho_s \vec{v}_s$ directly identifies the superfluid velocity:
$$\vec{v}_s(\vec{r}, t) = \frac{\hbar}{m_4} \vec{\nabla}\theta(\vec{r}, t).$$
Because the curl of any continuous gradient vanishes identically:
$$\vec{\nabla} \times \vec{v}_s = \frac{\hbar}{m_4} (\vec{\nabla} \times \vec{\nabla}\theta) \equiv 0.$$
Superfluid flow is strictly irrotational in simply-connected domains, forbidding conventional viscous dissipation, boundary friction, and solid-body rotation.

---

### 2. Tisza-Landau Two-Fluid Hydrodynamics
In the presence of thermal excitations (phonons and rotons), the fluid behaves as an interpenetrating mixture of two components:
$$\rho = \rho_n + \rho_s, \quad \vec{j} = \rho_n \vec{v}_n + \rho_s \vec{v}_s,$$
where $\rho_n$ carries the entire entropy content $S$ and shear viscosity $\eta_n$ of the fluid, while $\rho_s$ carries zero entropy and exhibits zero viscosity.
The hydrodynamic equations of motion are:
$$\frac{\partial \rho}{\partial t} + \vec{\nabla} \cdot (\rho_n \vec{v}_n + \rho_s \vec{v}_s) = 0,$$
$$\frac{\partial (\rho S)}{\partial t} + \vec{\nabla} \cdot (\rho S \vec{v}_n) = 0,$$
$$\frac{\partial \vec{v}_s}{\partial t} + \vec{\nabla}\left( \frac{1}{2} v_s^2 + \mu \right) = 0,$$
where $\mu$ is the chemical potential per unit mass. This dual-velocity framework predicts two independent sound propagation modes: **first sound** (pressure/density wave, $\vec{v}_n \approx \vec{v}_s$) and **second sound** (temperature/entropy wave where normal and superfluid components oscillate in antiphase $\rho_n \vec{v}_n + \rho_s \vec{v}_s = 0$, with no net mass flow).

---

### 3. Onsager-Feynman Circulation Quantization
When superfluid helium is placed in a rotating bucket, irrotational constraints prevent rigid rotation $\vec{v} = \vec{\Omega} \times \vec{r}$. Instead, rotation is accommodated by threading the fluid with an array of topological line singularities: **quantized vortex filaments**.
For any closed loop $\mathcal{C}$ enclosing a singularity:
$$\kappa \equiv \oint_{\mathcal{C}} \vec{v}_s \cdot d\vec{r} = \frac{\hbar}{m_4} \oint_{\mathcal{C}} \vec{\nabla}\theta \cdot d\vec{r} = \frac{\hbar}{m_4} \Delta \theta_{\mathcal{C}}.$$
Because the macroscopic wavefunction $\Psi$ must be single-valued under a complete $2\pi$ spatial circuit ($\Delta \theta_{\mathcal{C}} = 2\pi n, n \in \mathbb{Z}$):
$$\kappa = n \frac{h}{m_4} = n \kappa_0, \quad \kappa_0 = \frac{h}{m_4} \approx 9.97 \times 10^{-4}\text{ cm}^2/\text{s}.$$
Circulation is rigorously quantized in integer multiples of $\kappa_0$.

---

### 4. Microscopic Vortex Core Structure
In cylindrical coordinates $(r, \phi, z)$ with a straight vortex line aligned along the $z$-axis ($n = 1$), the phase is $\theta = \phi$. The azimuthal superfluid velocity is:
$$v_\theta(r) = \frac{\hbar}{m_4 r} = \frac{\kappa_0}{2\pi r}.$$
The spatial profile of the condensate density $\Psi(r) = \sqrt{\rho_0} f(r) e^{i\phi}$ is governed by the radial Gross-Pitaevskii equation:
$$\frac{\hbar^2}{2 m_4} \left[ \frac{1}{r} \frac{d}{dr} \left( r \frac{df}{dr} \right) - \frac{f}{r^2} \right] + \mu f - g \rho_0 f^3 = 0.$$
Introducing the dimensionless coordinate $u = r/\xi$ where $\xi = \hbar / \sqrt{2 m_4 \mu} = \hbar / \sqrt{2 m_4 g \rho_0}$ is the healing length, the boundary conditions demand $f(0) = 0$ (density depletion to zero at the singular core axis) and $f(u \to \infty) = 1$. The normalized density profile is accurately described by:
$$\frac{\rho_s(r)}{\rho_0} = f^2(r) \approx \frac{r^2}{r^2 + 2\xi^2}.$$
The total energy per unit length of a quantized vortex line confined within a cylinder of radius $R$ is:
$$\mathcal{E}_v = \int_\xi^R \frac{1}{2} \rho_s v_\theta^2 (2\pi r) dr = \frac{\pi \hbar^2 \rho_0}{m_4} \ln\left(\frac{R}{\xi}\right) = \frac{\rho_0 \kappa_0^2}{4\pi} \ln\left(\frac{R}{\xi}\right),$$
confirming that single-quantum vortices ($n = 1$) are energetically favored over higher-order vortices ($n > 1$) because energy scales quadratically with $n^2$.
