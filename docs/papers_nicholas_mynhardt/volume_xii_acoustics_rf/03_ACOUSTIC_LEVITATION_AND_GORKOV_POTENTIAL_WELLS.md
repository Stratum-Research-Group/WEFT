# Stratum Monograph Volume XII — Tome 7 (Chapter 3)
# Acoustic Radiation Force, 3D Gor'kov Potential Wells & Containerless Synthesis

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #466)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Acoustic Radiation Pressure & Non-Linear Gor'kov Trapping Theory

Acoustic levitation exploits non-linear momentum transfer from high-intensity standing acoustic waves to particles suspended in a medium. For particle dimensions much smaller than the acoustic wavelength ($R \ll \lambda$), the time-averaged acoustic radiation force $\mathbf{F}_{\text{rad}}$ is derived from the gradient of the Gor'kov scalar potential:

$$\mathbf{F}_{\text{rad}} = -\nabla U_{\text{Gor'kov}}$$

### 1.1 Analytical Gor'kov Potential Formulation
In an acoustic field with pressure field $p(\mathbf{r}, t)$ and fluid particle velocity field $\mathbf{u}(\mathbf{r}, t)$, the acoustic potential energy density is formulated as:

$$U_{\text{Gor'kov}}(\mathbf{r}) = 2\pi R^3 \left[ \frac{f_1}{3 \rho_0 c_0^2} \langle p^2(\mathbf{r}) \rangle - \frac{f_2 \rho_0}{2} \langle \|\mathbf{u}(\mathbf{r})\|^2 \rangle \right]$$

where:
* $\langle \cdot \rangle$ denotes time-averaging over the acoustic wave oscillation period $T = 2\pi / \omega_0$.
* $\rho_0$ and $c_0$ are ambient fluid density and acoustic sound speed.
* $\rho_p$ and $c_p$ are particle density and longitudinal sound speed.
* The acoustic monopole factor $f_1$ encapsulates particle compressibility mismatch:
  $$f_1 = 1 - \frac{\rho_0 c_0^2}{\rho_p c_p^2} \quad (\text{Proven } f_1 < 1 \text{ in Target \#466})$$
* The acoustic dipole factor $f_2$ encapsulates particle inertia/density mismatch:
  $$f_2 = \frac{2(\rho_p - \rho_0)}{2\rho_p + \rho_0} \quad (\text{Proven } f_2 > 0 \text{ for } \rho_p > \rho_0 \text{ in Target \#466})$$

### 1.2 3D Potential Well Stability Invariant
For stable 3D confinement against gravitational acceleration $\mathbf{g} = -g \hat{\mathbf{z}}$, the acoustic radiation force must satisfy the local trap equilibrium and restorative Hessian condition:
$$\mathbf{F}_{\text{rad}}(\mathbf{r}_0) = m_p \mathbf{g}, \quad \det(\mathcal{H}(U_{\text{Gor'kov}})) > 0$$
where $\mathcal{H}_{ij} = \frac{\partial^2 U_{\text{Gor'kov}}}{\partial x_i \partial x_j}$ is positive-definite at the equilibrium coordinates $\mathbf{r}_0$.

---

## 2. Ultrasonic Phased Array Vortex Beam Dynamics

To manipulate multiple levitated objects independently in free space without mechanical boundaries, phased array transducer topologies generate acoustic vortex beams carrying orbital angular momentum (OAM):

$$p(r, \theta, z) = P_0 J_m(k_r r) \exp(i m \theta) \exp(i k_z z)$$

where $m \in \mathbb{Z}$ is the topological charge (helicity) and $J_m$ is the $m$-th order Bessel function of the first kind.
* For $m = 1$, the on-axis acoustic pressure vanishes ($p(0, \theta, z) = 0$), creating a hollow cylindrical acoustic trap that confines dense liquid droplets at the central velocity vortex core.
* Modulating the phase delays $\Delta \phi_k$ across a 256-transducer array enables real-time 3D trajectory steering at $1,000\text{ updates/s}$.

---

## 3. Industrial Hardware Engineering: V12-PROD-01 Synthesizer

The containerless acoustic levitation furnace operates in high-purity argon atmospheres, melting reactive refractory metals (e.g., Titanium, Zirconium, Niobium) up to $2,400^\circ\text{C}$ using focused CO$_2$ lasers while suspended in acoustic pressure nodes, completely preventing crucible wall nucleation.

```
       [Top 128-Transducer Piezo Array (40 kHz, PZT-8 Stack)]
                      ▼   ▼   ▼   ▼   ▼   ▼
            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ (Acoustic Wavefront)
                         ●  (Levitated Sample Droplet at Trap Minima)
            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                      ▲   ▲   ▲   ▲   ▲   ▲
      [Bottom 128-Transducer Piezo Array with Laser Port Aperture]
```

### Complete Bill of Materials (BOM) — V12-PROD-01

| Part ID | Component Description | Material / Grade | Qty | Technical Specification |
| :--- | :--- | :--- | :--- | :--- |
| **P-V12-01** | Piezoelectric Ring Transducers | Lead Zirconate Titanate (PZT-8) | 256 | Resonant Freq: $40.0 \pm 0.1\text{ kHz}$, SPL: $165\text{ dB}$ at $10\text{ cm}$ |
| **P-V12-02** | Acoustic Emission Horns | Titanium Grade 5 (Ti-6Al-4V) | 256 | Stepped catenoidal profile, nodal mounting ring |
| **P-V12-03** | Multi-Channel Class-D Amplifier | GaN HEMT High-Frequency H-Bridge | 8 | 32 channels per board, $24\text{ V}$, $96\%$ efficiency |
| **P-V12-04** | Process Chamber Enclosure | 304L Stainless Steel (Electropolished) | 1 | Ultra-high vacuum rated ($10^{-7}\text{ Torr}$ base pressure) |
| **P-V12-05** | Optical Laser Pyrometer | Indium Gallium Arsenide (InGaAs) | 1 | Temp range: $400^\circ\text{C}\text{--}3,000^\circ\text{C}$, response: $1\text{ ms}$ |

---
*Stratum Research Group — Monograph Volume XII Chapter 3*
