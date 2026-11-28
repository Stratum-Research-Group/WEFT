# Stratum Monograph Volume XII — Tome 7 (Chapter 2)
# Acoustic Metamaterials, Westervelt Non-Linear Harmonics & Bloch Dispersion

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Non-Linear Acoustic Wave Dynamics (Westervelt Formulation)

In finite-amplitude acoustic propagation, higher-order non-linear terms cannot be neglected. As pressure amplitude increases, wave crests travel faster than troughs ($c = c_0 + \beta_{\text{ac}} u$), leading to progressive wavefront steepening and shock formation.

### 1.1 Non-Linear Energy Flux & Dissipation Invariant
The non-linear acoustic energy balance equation in thermoviscous fluids is formulated as:
$$\frac{\partial \mathcal{E}}{\partial t} + \nabla \cdot \mathbf{I} = -\mathcal{D}$$
where:
* **Acoustic Energy Density:** $\mathcal{E} = \frac{p^2}{2 \rho_0 c_0^2} + \frac{1}{2} \rho_0 \|\mathbf{u}\|^2 \ge 0$
* **Acoustic Intensity Vector:** $\mathbf{I} = p \mathbf{u}$
* **Thermoviscous Dissipation Function:** $\mathcal{D} = \frac{\delta}{\rho_0 c_0^4} \left(\frac{\partial p}{\partial t}\right)^2 \ge 0$

Because both $\mathcal{E} \ge 0$ and $\mathcal{D} \ge 0$ for all physical states, the total acoustic energy of an isolated acoustic field is strictly non-increasing over time:
$$\frac{d}{dt} \int_{\Omega} \mathcal{E} \, dV = -\int_{\Omega} \mathcal{D} \, dV \le 0$$

---

## 2. Phononic Metamaterials & Bloch-Floquet Dispersion Relations

In a 1D phononic crystal or acoustic metamaterial with periodic unit cell spatial period $a$, sound speed $c(x)$, and mass density $\rho(x)$, the acoustic pressure field obeys the Helmholtz equation with spatial periodicity:
$$\frac{d}{dx}\left(\frac{1}{\rho(x)} \frac{dp}{dx}\right) + \frac{\omega^2}{\rho(x) c(x)^2} p = 0$$

### 2.1 Transfer Matrix & Phononic Bandgap Invariant
Across an alternating bilayer unit cell of layer thicknesses $d_1, d_2$ ($a = d_1 + d_2$) with acoustic impedances $Z_1 = \rho_1 c_1$ and $Z_2 = \rho_2 c_2$, the Bloch wave vector $k(\omega)$ satisfies the Rytov dispersion relation:
$$\cos(k a) = \cos\left(\frac{\omega d_1}{c_1}\right) \cos\left(\frac{\omega d_2}{c_2}\right) - \frac{1}{2}\left(\frac{Z_1}{Z_2} + \frac{Z_2}{Z_1}\right) \sin\left(\frac{\omega d_1}{c_1}\right) \sin\left(\frac{\omega d_2}{c_2}\right)$$

### 2.2 Bandgap Existence Condition
When the right-hand side of the Rytov equation exceeds unity in absolute value:
$$\left|\cos\left(\frac{\omega d_1}{c_1}\right) \cos\left(\frac{\omega d_2}{c_2}\right) - \frac{1}{2}\left(\frac{Z_1}{Z_2} + \frac{Z_2}{Z_1}\right) \sin\left(\frac{\omega d_1}{c_1}\right) \sin\left(\frac{\omega d_2}{c_2}\right)\right| > 1$$
the Bloch wave vector $k$ becomes purely complex ($k = \frac{n\pi}{a} + i \alpha$). Propagating acoustic waves decay exponentially with spatial attenuation factor $\alpha(\omega) > 0$, forming a **complete phononic bandgap (forbidden transmission zone)**.

---

## 3. Radiation Force & Gor'kov Acoustic Potential Bounds

For small spherical particles (radius $R \ll \lambda$) suspended in an acoustic standing wave field, the time-averaged acoustic radiation force $\mathbf{F}_{\text{rad}}$ is derived from the gradient of the Gor'kov acoustic potential $U_{\text{Gor'kov}}$:
$$\mathbf{F}_{\text{rad}} = -\nabla U_{\text{Gor'kov}}$$

where:
$$U_{\text{Gor'kov}} = 2\pi R^3 \left[ \frac{f_1}{3 \rho_0 c_0^2} \langle p^2 \rangle - \frac{f_2 \rho_0}{2} \langle \|\mathbf{u}\|^2 \rangle \right]$$
with acoustic monopole factor $f_1 = 1 - \frac{\rho_0 c_0^2}{\rho_p c_p^2}$ and dipole factor $f_2 = \frac{2(\rho_p - \rho_0)}{2\rho_p + \rho_0}$.

Stable trapping equilibrium positions occur at the local minima of $U_{\text{Gor'kov}}$, where the Hessian matrix is positive definite:
$$\nabla^2 U_{\text{Gor'kov}} > 0$$
ensuring non-divergent 3D containerless acoustic trapping.

---

## 4. Hardware Manufacturing Specifications & BOM

| Subsystem Identifier | Subsystem Name | Key Physical Components | Tolerance / Spec |
| :--- | :--- | :--- | :--- |
| **V12-SYS-01** | High-Power Acoustic Resonator | Lead Zirconate Titanate (PZT-8) ring stack, Titanium Grade 5 sonotrode horn, alumina nodal isolators | Resonant frequency: $20.0 \pm 0.05\text{ kHz}$, Mechanical $Q_m > 1,200$ |
| **V12-SYS-02** | Acoustic Metamaterial Panel | Additively manufactured 316L stainless steel honeycomb matrix, silicone elastomer inclusions | Bandgap: $850\text{ Hz}\text{--}2.4\text{ kHz}$, Transmission loss: $> 42\text{ dB}$ |
| **V12-SYS-03** | Sub-Terahertz Waveguide Coupler | OFHC copper split-block, 50 nm electroplated gold lining, WR-6 flange interface | Insertion loss: $< 0.18\text{ dB/cm}$ at 140 GHz, VSWR $< 1.15$ |

---
*Stratum Research Group — Monograph Volume XII Chapter 2*
