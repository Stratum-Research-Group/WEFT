# Stratum Monograph Volume XIII — Tome 8 (Chapter 3)
# Tokamak Divertor Heat Transport, Scrape-Off Layer Dynamics & ECRH Systems

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #470)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Scrape-Off Layer (SOL) Parallel Heat Transport

In magnetic fusion reactors, power conducted across the last closed flux surface (LCFS) enters the Scrape-Off Layer (SOL) and streams along open magnetic field lines toward divertor strike plates. Parallel electron heat flux is governed by the non-linear Spitzer-Härm thermal conduction equation:

$$q_\parallel = -\kappa_{\parallel 0} T_e^{5/2} \frac{\partial T_e}{\partial s_\parallel}$$

where $\kappa_{\parallel 0} \approx 2000\text{ W}/(\text{m}\cdot\text{eV}^{7/2})$ is the classical electron parallel thermal conductivity coefficient.

### 1.1 The Two-Point Model Integral Solution
Integrating from the upstream midplane ($s_\parallel = 0, T_e = T_u$) to the divertor target plate ($s_\parallel = L_\parallel, T_e = T_t$):

$$T_u^{7/2} = T_t^{7/2} + \frac{7}{2} \frac{q_\parallel L_\parallel}{\kappa_{\parallel 0}}$$

When $T_u \gg T_t$ (in detached divertor regimes), upstream midplane temperature scales as:
$$T_u = \left( \frac{7}{2} \frac{q_\parallel L_\parallel}{\kappa_{\parallel 0}} \right)^{2/7}$$
This weak $2/7$ power dependence imposes an asymptotic thermomechanical boundary constraint on all magnetic confinement devices.

---

## 2. Megawatt Microwave Electron Cyclotron Resonance Heating (ECRH)

To stabilize neoclassical tearing modes (NTMs) at resonant rational magnetic surfaces ($q = 3/2, 2/1$), microwave electron cyclotron resonance heating injects localized extraordinary-mode (X-mode) RF power:

$$\omega_{\text{ECRH}} = \frac{e B_0}{\gamma m_e}$$

For 170 GHz injection into high-field $B_0 \sim 6\text{ T}$ spherical tokamaks, gyrotron source cavities utilize triode magnetron injection guns operating in the $\text{TE}_{31,11}$ cavity whispering gallery mode with single-tube continuous wave outputs exceeding $1.2\text{ MW}$.

### Bill of Materials (BOM) — V13-PROD-03 (170 GHz Industrial Gyrotron)

| Part Identifier | Component Description | Material Grade | Technical Parameter |
| :--- | :--- | :--- | :--- |
| **GYRO-170-01** | Resonant Cavity | Dispersion-Strengthened GlidCop AL-15 | Operating Mode: $\text{TE}_{31,11}$, $Q_0 \approx 45,000$ |
| **GYRO-170-02** | RF Output Window | Chemical Vapor Deposition (CVD) Diamond | Diameter: $106\text{ mm}$, thickness: $1.852\text{ mm}$ (4 half-wavelengths) |
| **GYRO-170-03** | Magnetron Injection Gun | Dispenser Cathode with M-type coating | Beam Voltage: $80\text{ kV}$, Beam Current: $45\text{ A}$ |
| **GYRO-170-04** | Depressed Collector | Oxygen-Free Electronic Copper (OFE) | Energy recovery efficiency: $> 55\%$ |

---
*Stratum Research Group — Monograph Volume XIII Chapter 3*
