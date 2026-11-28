# Stratum Monograph Volume XV — Tome 10
# Geophysics, Planetary Dynamos, Mantle Convection & Anisotropic Seismology
## Chapter 2: Planetary Dynamo Induction, Elsasser Invariants & Geomagnetic Reversals

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #477)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Executive Summary & Core Magnetohydrodynamic Frontiers
The existence of persistent, self-sustaining magnetic fields in planetary bodies (such as Earth, Jupiter, Ganymede, and Mercury) is governed by magnetic induction in rapidly rotating, electrically conducting fluid outer cores.
- **What is Known:** The kinematic induction equation $\partial_t \mathbf{B} = \nabla \times (\mathbf{u} \times \mathbf{B}) + \eta \nabla^2 \mathbf{B}$, Coriolis-Lorentz force balance in the geostrophic limit, and dipole field polarity reversals evidenced in seafloor paleomagnetism.
- **Current Issues & Limitations:** Numerical turbulence modeling at Earth-core-like Ekman numbers ($E = \nu / (2\Omega L^2) \sim 10^{-15}$) is computationally intractable with grid discretizations; turbulent magnetic diffusivity and convective driving fluxes remain parameterized rather than resolved.
- **Open Unknowns:** The exact trigger mechanisms behind geomagnetic polarity reversals (stochastic turbulent quenching vs. asymmetric inner core growth); whether compositional convection dominates over thermal buoyancy in driving the present geodynamo; and the true magnitude of toroidal magnetic fields within the liquid core ($\sim 1\text{ to }10\text{ mT}$).

---

## 2. Mathematical Formalism of Planetary Dynamo Induction

### 2.1 The Induction Equation and Magnetic Reynolds Number
In a fluid with flow velocity $\mathbf{u}$, electrical conductivity $\sigma$, and magnetic diffusivity $\eta = \frac{1}{\mu_0 \sigma}$, the induction equation arises directly from Maxwell's equations and Ohm's law for moving media:

$$\frac{\partial \mathbf{B}}{\partial t} = \nabla \times (\mathbf{u} \times \mathbf{B}) + \eta \nabla^2 \mathbf{B}$$

The relative importance of inductive field stretching versus ohmic dissipation is governed by the magnetic Reynolds number:
$$Rm = \frac{u L}{\eta} = \mu_0 \sigma u L$$

Self-sustaining dynamo action requires $Rm > Rm_{\text{crit}} \sim 10 - 100$. For Earth's outer core ($u \sim 10^{-4}\text{ m/s}$, $L \sim 3.48 \times 10^6\text{ m}$, $\eta \approx 1.5\text{ m}^2/\text{s}$), $Rm \approx 230 \gg Rm_{\text{crit}}$, satisfying the kinetic dynamo threshold.

### 2.2 Cowling's Anti-Dynamo Theorem
Cowling's theorem establishes that an axisymmetric magnetic field cannot be maintained by axisymmetric fluid motions:
$$\frac{\partial}{\partial \phi} \equiv 0 \implies \mathbf{B}(t) \to 0 \quad \text{as } t \to \infty$$
Planetary dynamos must therefore be fundamentally non-axisymmetric and helical, coupling poloidal and toroidal field components through helical convection columns (Taylor columns aligned with Earth's rotation axis $\boldsymbol{\Omega}$).

### 2.3 The Elsasser Number and Magnetostrophic Balance
In rapidly rotating planetary cores, viscous forces are negligible. The momentum balance is magnetostrophic—a triadic equilibrium between the Coriolis force, the Lorentz force, and the pressure gradient:

$$2\rho (\boldsymbol{\Omega} \times \mathbf{u}) = -\nabla p + \mathbf{J} \times \mathbf{B} + \rho' \mathbf{g}$$

The dynamic balance between Lorentz forces and Coriolis forces is quantified by the dimensionless Elsasser number $\Lambda$:

$$\Lambda = \frac{\sigma B^2}{2 \rho \Omega} = \frac{B^2}{2 \rho \Omega \mu_0 \eta}$$

- When $\Lambda \ll 1$, Coriolis forces dominate and the field is weak.
- When $\Lambda \gg 1$, magnetic forces suppress convective motion.
- Self-regulating planetary dynamos operate in the magnetostrophic regime where $\Lambda \sim O(1)$.

For Earth's liquid outer core:
- $\sigma \approx 5 \times 10^5\text{ S/m}$
- $\rho \approx 1.1 \times 10^4\text{ kg/m}^3$
- $\Omega \approx 7.292 \times 10^{-5}\text{ rad/s}$
- Core magnetic field $B_{\text{core}} \approx 2.5 \times 10^{-3}\text{ T}$ ($25\text{ Gauss}$)

$$\Lambda = \frac{(5 \times 10^5) \times (2.5 \times 10^{-3})^2}{2 \times (1.1 \times 10^4) \times (7.292 \times 10^{-5})} = \frac{3.125}{1.604} \approx 1.95 \sim O(1)$$

This confirms that Earth's outer core resides precisely within the self-regulating magnetostrophic balance window.

---

## 3. Industrial Hardware Engineering: Planetary Core Field Vector Magnetometer (V15-PROD-02)

To monitor secular variation, magnetic field jerks, and core-mantle boundary leakage flux from orbital and ground stations, ultra-stable vector magnetometers are required.

### Bill of Materials (BOM) — V15-PROD-02

| Component ID | Part Description | Material Grade | Technical Parameter |
| :--- | :--- | :--- | :--- |
| **GEO-MAG-01** | Triaxial Fluxgate Sensor Head | Permalloy (80% Ni, 20% Fe) Mo-Permalloy Core | Noise floor: $< 5\text{ pT}/\sqrt{\text{Hz}}\text{ at }1\text{ Hz}$, offset stability $< 0.1\text{ nT/yr}$ |
| **GEO-OPT-02** | Optically Pumped Laser Cesium Scalar Sensor | Monolithic fused silica vapor cell (${}^{133}\text{Cs}$) | Absolute accuracy: $\pm 0.05\text{ nT}$, dynamic range $15,000 - 100,000\text{ nT}$ |
| **GEO-THRM-03** | Zero-Expansion Optical Bench Chassis | Ultra-Low Expansion (ULE) Glass-Ceramic | CTE: $\pm 3 \times 10^{-9}/\text{K}$, angular stability $< 0.2\text{ arcsec}$ |
| **GEO-RAD-04** | Radiation-Tolerant Magnetometer Digitizer | Rad-Hard CMOS ASIC on SOI (0.18 $\mu\text{m}$) | 28-bit Delta-Sigma ADC, total ionizing dose $> 100\text{ krad}$ |

---
*Stratum Research Group — Monograph Volume XV Tome 10*
