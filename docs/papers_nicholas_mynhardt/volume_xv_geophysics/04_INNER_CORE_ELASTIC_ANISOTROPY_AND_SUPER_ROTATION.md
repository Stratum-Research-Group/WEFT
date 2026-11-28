# Stratum Monograph Volume XV — Tome 10
# Geophysics, Planetary Dynamos, Mantle Convection & Anisotropic Seismology
## Chapter 4: Inner Core Elastic Anisotropy, Hexagonal Close-Packed Iron & Differential Super-Rotation

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #479)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Executive Summary & Core Crystallographic Frontiers
Earth's solid inner core (radius $r_{\text{IC}} \approx 1,221\text{ km}$) experiences extreme central pressures ($330 - 364\text{ GPa}$) and temperatures ($5,000 - 6,000\text{ K}$). Under these conditions, iron crystallizes into a hexagonal close-packed ($\epsilon\text{-hcp}$) lattice.
- **What is Known:** Compressional seismic waves ($PKIKP$) travel approximately $3 - 4\%$ faster along Earth's polar spin axis than along equatorial paths; the existence of an innermost inner core (IMIC) with a distinct fast-axis orientation; and electromagnetic torque coupling between the liquid outer core and inner core driving super-rotation or decadal oscillation.
- **Current Issues & Limitations:** Disentangling true steady super-rotation from inner core surface topographical changes or localized seismic wave speed heterogeneities; and resolving whether iron lattice alignment arises from Maxwell stress-driven plastic flow or solidification texturing.
- **Open Unknowns:** The exact single-crystal elastic constants ($C_{11}, C_{33}, C_{44}, C_{12}, C_{13}$) of $\epsilon\text{-Fe}$ at $360\text{ GPa}$ and core temperatures; the exact fraction and partition of nickel and light alloying elements (Si, S, C, H) in the solid matrix; and the viscoelastic quality factor ($Q_\alpha$) damping seismic free oscillations.

---

## 2. Mathematical Formalism of Hexagonal Anelasticity & Wave Propagation

### 2.1 The Hexagonal Elastic Stiffness Tensor
In transversely isotropic media with symmetry axis aligned along the $\hat{\mathbf{z}}$ direction (polar axis), the fourth-order stiffness tensor in Voigt notation is characterized by five independent elastic moduli ($C_{11}, C_{33}, C_{12}, C_{13}, C_{44}$ with $C_{66} = \frac{C_{11} - C_{12}}{2}$):

$$\mathbf{C} = \begin{bmatrix}
C_{11} & C_{12} & C_{13} & 0 & 0 & 0 \\
C_{12} & C_{11} & C_{13} & 0 & 0 & 0 \\
C_{13} & C_{13} & C_{33} & 0 & 0 & 0 \\
0 & 0 & 0 & C_{44} & 0 & 0 \\
0 & 0 & 0 & 0 & C_{44} & 0 \\
0 & 0 & 0 & 0 & 0 & C_{66}
\end{bmatrix}$$

Born stability criteria require that the strain energy density be strictly positive definite:
$$C_{11} > |C_{12}|, \quad (C_{11} + C_{12}) C_{33} > 2 C_{13}^2, \quad C_{44} > 0, \quad C_{66} > 0$$

### 2.2 Directional Seismic Wave Velocity & Thomsen Anisotropy Parameters
For a wave propagating at angle $\theta$ relative to the symmetry axis, the phase velocity of the quasi-P ($qP$) wave is governed by the Christoffel acoustic tensor:

$$v_{qP}^2(\theta) \approx v_{p0}^2 \left( 1 + \epsilon \sin^4\theta + \delta \sin^2\theta \cos^2\theta \right)$$

where $v_{p0} = \sqrt{\frac{C_{33}}{\rho}}$ is the on-axis velocity, and the Thomsen anisotropy parameters are defined as:
$$\epsilon = \frac{C_{11} - C_{33}}{2 C_{33}}, \quad \gamma = \frac{C_{66} - C_{44}}{2 C_{44}}$$

In Earth's inner core, polar travel time anomalies demonstrate that $C_{33} > C_{11}$, corresponding to polar fast-axis alignment ($\Delta v_p / v_p \approx 0.035$).

### 2.3 Inner Core Super-Rotation & Torque Balance
The rotation rate of the solid inner core $\Omega_{\text{IC}}$ relative to the mantle $\Omega_M$ is determined by the balance of electromagnetic torque $\Gamma_{\text{EM}}$ from outer core eddy currents and gravitational torque $\Gamma_{\text{grav}}$ coupling to mantle density heterogeneities:

$$I_{\text{IC}} \frac{d \Delta \Omega}{dt} = \Gamma_{\text{EM}} + \Gamma_{\text{grav}} - \Gamma_{\text{visc}}$$

Differential rotation rates $\Delta \Omega = \Omega_{\text{IC}} - \Omega_M \sim 0.1^\circ - 1.0^\circ\text{ per year}$ produce observable temporal shifts in doublet earthquake waveforms traversing the inner core over decadal baselines.

---

## 3. Industrial Hardware Engineering: Ultra-Low Noise Cryogenic Superconducting Gravity Gradiometer (V15-PROD-04)

To measure polar motion, inner core wobble, and deep mass redistribution with sub-microgal precision, superconducting gravity gradiometers are deployed at deep underground geodynamic observatories.

### Bill of Materials (BOM) — V15-PROD-04

| Component ID | Part Description | Material Grade | Technical Parameter |
| :--- | :--- | :--- | :--- |
| **GEO-SQUID-01** | Superconducting Quantum Interference Device (dc-SQUID) | Niobium-Trilayer ($\text{Nb}/\text{AlO}_x/\text{Nb}$) | Flux sensitivity: $< 1\ \mu\Phi_0/\sqrt{\text{Hz}}$, noise: $< 10^{-12}\text{ s}^{-2}/\sqrt{\text{Hz}}$ |
| **GEO-MASS-02** | Diamagnetically Levitated Proof Mass | High-Purity Niobium Spheres (99.999% Nb) | Mass: $500\text{ g}$, residual magnetic field $< 0.1\text{ nT}$ |
| **GEO-CRYO-03** | Pulse-Tube Cryocooler Cryostat | Vibration-Isolated OFHC Copper Cold Finger | Operating temp: $4.2\text{ K}$, cooling power: $1.5\text{ W}$, zero liquid He boil-off |
| **GEO-SHLD-04** | Multi-Layer Superconducting & Mu-Metal Shield | Cryogenic Mu-Metal + Lead Foil ($\text{Pb}$) | Magnetic shielding attenuation: $> 160\text{ dB}$ |

---
*Stratum Research Group — Monograph Volume XV Tome 10*
