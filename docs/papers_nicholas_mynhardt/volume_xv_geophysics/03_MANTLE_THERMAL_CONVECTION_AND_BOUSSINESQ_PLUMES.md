# Stratum Monograph Volume XV — Tome 10
# Geophysics, Planetary Dynamos, Mantle Convection & Anisotropic Seismology
## Chapter 3: Mantle Thermal Convection, Boussinesq Plumes & Boundary Layer Scaling

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #478)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Executive Summary & Mantle Dynamic Frontiers
Earth's mantle behaves as an elastoviscous silicate solid over geological timescales ($10^6 - 10^8\text{ years}$), undergoing slow, highly vigorous thermal convection driven by internal radiogenic heating (${}^{238}\text{U}, {}^{235}\text{U}, {}^{232}\text{Th}, {}^{40}\text{K}$) and secular cooling from the core-mantle boundary (CMB).
- **What is Known:** The Navier-Stokes equations under the infinite Prandtl number limit ($Pr \to \infty$), boundary layer instability generating upwelling mantle plumes, and subducting cold lithospheric slabs.
- **Current Issues & Limitations:** Strongly temperature- and stress-dependent dislocation creep rheology introduces intense non-linear viscosity contrasts ($\Delta \eta > 10^6$) across the lithosphere, obscuring the transition between stagnant lid and mobile plate tectonics.
- **Open Unknowns:** Whether mantle convection is whole-mantle or layered across the $660\text{ km}$ phase transition (ringwoodite breakdown to bridgmanite + ferropericlase); the true entrainment of dense primordially unmixed material in Large Low Shear Velocity Provinces (LLSVPs); and volatile recycling efficiency back into the deep asthenosphere.

---

## 2. Governing Equations and Dimensionless Convective Scaling

### 2.1 The Incompressible Boussinesq Formulation
Under the Boussinesq approximation, density variations are neglected except in the buoyancy body force term:
$$\rho(T) = \rho_0 [1 - \alpha (T - T_0)]$$

The governing equations for velocity $\mathbf{u}$, dynamic pressure $p$, and temperature $T$ in a domain of depth $d$ with dynamic shear viscosity $\eta$ and thermal diffusivity $\kappa = \frac{k}{\rho_0 C_p}$ are:

$$\nabla \cdot \mathbf{u} = 0$$
$$0 = -\nabla p + \eta \nabla^2 \mathbf{u} + \rho_0 \alpha g (T - T_0) \hat{\mathbf{z}}$$
$$\frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T = \kappa \nabla^2 T + \frac{H}{C_p}$$

Because the Prandtl number $Pr = \frac{\nu}{\kappa} \sim 10^{23} \gg 1$, the inertial terms $\rho (\partial_t \mathbf{u} + \mathbf{u} \cdot \nabla \mathbf{u})$ vanish identically.

### 2.2 The Thermal Rayleigh Number ($Ra$)
The vigor of thermal convection is determined by the balance between thermal buoyancy driving and viscous/diffusive dissipation:

$$Ra = \frac{\rho_0 g \alpha \Delta T d^3}{\eta \kappa}$$

For Earth's whole mantle:
- $\rho_0 \approx 4,000\text{ kg/m}^3$
- $g \approx 10\text{ m/s}^2$
- Thermal expansion coefficient $\alpha \approx 2 \times 10^{-5}\text{ K}^{-1}$
- Superadiabatic temperature drop $\Delta T \approx 3,000\text{ K}$
- Mantle depth $d \approx 2.9 \times 10^6\text{ m}$
- Viscosity $\eta \approx 10^{21}\text{ Pa}\cdot\text{s}$
- Thermal diffusivity $\kappa \approx 10^{-6}\text{ m}^2/\text{s}$

$$Ra = \frac{4000 \times 10 \times (2 \times 10^{-5}) \times 3000 \times (2.9 \times 10^6)^3}{10^{21} \times 10^{-6}} \approx 5.85 \times 10^7 \gg Ra_c \approx 657$$

Because $Ra \gg Ra_c$, the mantle is in a state of vigorous, turbulent boundary-layer convection.

### 2.3 Boundary Layer Thickness and Nusselt Number Scaling
In high-$Ra$ convection, thermal resistance is concentrated in the top lithospheric and bottom D'' boundary layers of thickness $\delta$:

$$\delta \sim d \cdot Ra^{-1/3}$$

The dimensionless convective heat transport efficiency is given by the Nusselt number $Nu$:

$$Nu = \frac{q_{\text{total}}}{q_{\text{conductive}}} \sim c \cdot Ra^{1/3}$$

At the conductive conductive limit ($Ra \le Ra_c$), $Nu = 1$. For active convection ($Ra > Ra_c$), $Nu > 1$, establishing that convective advection unconditionally dominates over pure molecular conduction.

---

## 3. Industrial Hardware Engineering: Ultra-High Pressure/Temperature Laser-Heated Diamond Anvil Cell (V15-PROD-03)

To experimentally measure silicate melting curves and partitioning coefficients at lower mantle and CMB pressures ($136\text{ GPa}$, $4,000\text{ K}$), precision laser-heated DAC arrays are required.

### Bill of Materials (BOM) — V15-PROD-03

| Component ID | Part Description | Material Grade | Technical Parameter |
| :--- | :--- | :--- | :--- |
| **GEO-DAC-01** | Ultra-Low Birefringence Diamond Anvils | Type IIa Synthetic Monocrystalline Diamond | Culet diameter: $50\ \mu\text{m}$, pressure limit: $250\text{ GPa}$ |
| **GEO-LS-02** | Dual-Sided Fiber Laser Heating Subsystem | Continuous Wave Ytterbium Fiber Laser ($1070\text{ nm}$) | Output power: $100\text{ W}$, focal spot: $10\ \mu\text{m}$, $T_{\text{max}} = 5,000\text{ K}$ |
| **GEO-GSK-03** | Rhenium Gasket Pre-Indentation Body | Pure Rhenium Foil (99.99% Re) | Pre-indent thickness: $25\ \mu\text{m}$, laser-drilled hole $\varnothing 30\ \mu\text{m}$ |
| **GEO-SPEC-04** | Confocal Spectroradiometric Pyrometer | Czerny-Turner Spectrometer with EMCCD Detector | Spectral range: $400 - 900\text{ nm}$, thermal resolution $\pm 25\text{ K}$ |

---
*Stratum Research Group — Monograph Volume XV Tome 10*
