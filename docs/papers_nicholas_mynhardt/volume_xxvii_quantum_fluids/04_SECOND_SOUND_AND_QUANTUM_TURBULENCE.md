# Volume XXVII: Quantum Fluids and Superfluid Hydrodynamics
## Chapter 4: Second Sound, Thermal Counterflow, and Mutual Friction in Quantum Turbulence

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Classification:** Theoretical Condensed Matter Physics / Quantum Turbulence / Non-Linear Hydrodynamics  
**Date:** November 2026  

---

### Abstract
We present a rigorous hydrodynamic, thermodynamic, and non-linear kinetic formulation of thermal transport and quantum turbulence in superfluid $^4\text{He}$. Starting from the linearized two-fluid Landau equations, we derive the propagation of second sound—an undamped temperature-entropy wave where the normal fluid and superfluid oscillate in strict thermal counterflow with zero net mass displacement ($\rho_n \vec{v}_n + \rho_s \vec{v}_s = 0$). We derive the analytical second sound speed $u_2^2 = \frac{\rho_s S^2 T}{\rho_n C_v}$, explaining its precipitous drop to zero at the lambda point. At high heat fluxes exceeding the critical threshold, counterflow instability drives the spontaneous generation of a dense, disordered tangle of quantized vortex lines: **quantum turbulence**. We formalize Gorter-Mellink mutual friction mediated by roton-vortex scattering and solve Vinen’s non-linear differential equation for vortex line length density $\frac{dL}{dt} = \alpha v_{ns} L^{3/2} - \beta L^2$, demonstrating the exact equilibrium scaling $L_{\text{steady}} = (\alpha v_{ns} / \beta)^2$ and the $t^{-3/2}$ Kolmogorov turbulence decay law.

---

### 1. Second Sound Wave Equation and Wave Velocity
In ordinary single-component fluids, thermal gradients relax purely diffusively via Fourier heat conduction $\frac{\partial T}{\partial t} = D_{\text{th}} \nabla^2 T$. In superfluids, heat is transported convectively by the relative motion of the normal fluid and superfluid: **thermal counterflow**.
Setting the net mass flux to zero:
$$\vec{j} = \rho_n \vec{v}_n + \rho_s \vec{v}_s = 0 \implies \vec{v}_s = -\frac{\rho_n}{\rho_s} \vec{v}_n.$$
The counterflow velocity is defined as:
$$\vec{v}_{ns} \equiv \vec{v}_n - \vec{v}_s = \left( 1 + \frac{\rho_n}{\rho_s} \right) \vec{v}_n = \frac{\rho}{\rho_s} \vec{v}_n.$$
The entropy current is carried entirely by the normal fluid: $\vec{q} = \rho S T \vec{v}_n = \rho_s S T \vec{v}_{ns}$.
Linearizing the two-fluid acceleration and entropy equations:
$$\frac{\partial \vec{v}_s}{\partial t} = -\vec{\nabla}\mu = S \vec{\nabla}T - \frac{1}{\rho}\vec{\nabla}P,$$
$$\frac{\partial (\rho S)}{\partial t} = -\rho S \vec{\nabla} \cdot \vec{v}_n = \rho C_v \frac{\partial T}{\partial t},$$
where $C_v = T (\frac{\partial S}{\partial T})_v$ is the specific heat capacity at constant volume.
Taking the time derivative of the entropy continuity equation and combining with the equation for $\frac{\partial \vec{v}_{ns}}{\partial t}$ yields the hyperbolic wave equation for temperature oscillations:
$$\frac{\partial^2 T}{\partial t^2} = u_2^2 \nabla^2 T,$$
where the second sound velocity is given by:
$$u_2 = \sqrt{\frac{\rho_s S^2 T}{\rho_n C_v}}.$$
At $T \approx 1.6\text{ K}$, $u_2 \approx 20\text{ m/s}$. As $T \to T_\lambda$, the superfluid fraction $\rho_s / \rho \to 0$, causing $u_2 \to 0$.

---

### 2. Gorter-Mellink Mutual Friction
When the counterflow velocity exceeds a critical threshold $v_{ns} > v_{c1} \sim 1\text{ mm/s}$, the smooth laminar motion of the two fluids breaks down. Thermal rotons and phonons in the normal fluid scatter inelastically against quantized vortex filaments. This scattering transfers momentum between the components, exerting a mutual friction force per unit volume:
$$\vec{F}_{\text{sn}} = A_{\text{GM}} \rho_n \rho_s (\vec{v}_n - \vec{v}_s)^3,$$
where $A_{\text{GM}}$ is the temperature-dependent Gorter-Mellink mutual friction parameter.
The microscopic origin of mutual friction arises from the Hall-Vinen force per unit vortex length:
$$\vec{f}_v = \rho_s \vec{\kappa} \times (\vec{v}_L - \vec{v}_s) = -B \frac{\rho_n \rho_s}{2\rho} \vec{\kappa} \times [\vec{\kappa} \times (\vec{v}_n - \vec{v}_s)] - B' \frac{\rho_n \rho_s}{2\rho} \vec{\kappa} \times (\vec{v}_n - \vec{v}_s),$$
where $\vec{v}_L$ is the vortex line velocity, and $B, B'$ are dimensionless mutual friction coefficients measured via second sound attenuation.

---

### 3. Vinen's Dynamical Vortex Tangle Model
In steady-state counterflow turbulence, the vortex lines form an isotropic, chaotic tangle characterized by the vortex line density $L$ (total length of vortex lines per unit volume, $[L] = \text{cm}^{-2}$).
W. F. Vinen formulated the phenomenological equation governing the competition between vortex generation by Magnus expansion and vortex decay by reconnection and Kelvin wave radiation:
$$\frac{dL}{dt} = \alpha v_{ns} L^{3/2} - \beta L^2,$$
where the production coefficient $\alpha \approx \frac{B \rho_n}{2\rho}$ represents vortex stretching driven by relative counterflow, and the decay coefficient $\beta \approx \frac{\kappa_0}{2\pi} \chi_2$ represents vortex self-reconnection and acoustic sound radiation.
In the steady-state limit ($dL/dt = 0$):
$$\alpha v_{ns} L_{\text{steady}}^{3/2} = \beta L_{\text{steady}}^2 \implies L_{\text{steady}} = \left( \frac{\alpha}{\beta} \right)^2 v_{ns}^2.$$
The equilibrium vortex line density scales strictly quadratically with the counterflow velocity:
$$L_{\text{steady}} = \gamma^2 v_{ns}^2, \quad \gamma \equiv \frac{\alpha}{\beta}.$$
The mean inter-vortex spacing is $\ell = L^{-1/2} = \frac{1}{\gamma v_{ns}}$.

---

### 4. Quantum Turbulence Decay and Kolmogorov Scaling
When the external heat flux is abruptly switched off ($v_{ns} \to 0$), the tangle decays freely:
$$\frac{dL}{dt} = -\beta L^2 \implies \frac{1}{L(t)} - \frac{1}{L(0)} = \beta t \implies L(t) = \frac{L(0)}{1 + \beta L(0) t} \approx \frac{1}{\beta t}.$$
On spatial scales larger than the inter-vortex spacing ($\lambda \gg \ell$), energy cascades conservatively through vortex bundle interactions without internal viscosity, following Kolmogorov's classical $-5/3$ energy spectrum:
$$E(k) = C_K \epsilon_{\text{diss}}^{2/3} k^{-5/3}.$$
At length scales below $\ell$, vortex reconnections generate high-frequency helical Kelvin waves along vortex cores. These Kelvin waves cascade to microscopic scales where their energy is radiated away as acoustic phonons, establishing the bridge between quantum vorticity and classical turbulence.
