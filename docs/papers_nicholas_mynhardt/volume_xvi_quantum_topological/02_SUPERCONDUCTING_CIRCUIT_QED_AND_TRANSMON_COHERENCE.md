# Stratum Monograph Volume XVI — Tome 11
# Quantum Information, Topological Phases & Anyonic Braiding
## Chapter 2: Superconducting Circuit QED, Transmon Hamiltonians & Cavity Dispersive Invariants

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #481)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Executive Summary & Circuit QED Frontiers
Superconducting circuit quantum electrodynamics (cQED) couples non-linear artificial atoms—predominantly transmon qubits—to distributed coplanar waveguide (CPW) microwave resonators or 3D superconducting cavities.
- **What is Known:** The transmon operates in the large Josephson-to-charging energy regime ($E_J / E_C \gg 1$), which exponentially suppresses sensitivity to background charge noise while retaining sufficient negative anharmonicity ($\alpha \approx -E_C$) for selective addressability.
- **Current Issues & Limitations:** Dielectric two-level system (TLS) defect losses at material interfaces (substrate-metal, metal-air, substrate-air) that limit qubit energy relaxation times ($T_1 \sim 100 - 300\ \mu\text{s}$); residual thermal photon populations in readout cavities causing dephasing ($T_\phi$).
- **Open Unknowns:** Scalable 3D integration routing without creating spurious electromagnetic modes; the true microscopic nature of non-equilibrium quasiparticle generation during microwave readout pulses; and microwave crosstalk suppression in high-density 2D multi-qubit surface code layouts.

---

## 2. Mathematical Formalism of Transmon Physics & Dispersive Coupling

### 2.1 The Transmon Hamiltonian and Charge Dispersion Suppression
A transmon consists of a Josephson junction shunted by an engineered large capacitor $C_\Sigma = C_J + C_B$, with charging energy $E_C = \frac{e^2}{2 C_\Sigma}$ and Josephson coupling energy $E_J = \frac{I_c \Phi_0}{2\pi}$.

The exact quantum Hamiltonian in the charge basis is:
$$\hat{H} = 4 E_C (\hat{n} - n_g)^2 - E_J \cos \hat{\phi}$$

In the transmon regime where $E_J / E_C \approx 50 - 100$, the transition frequency between the ground and first excited states is:
$$\omega_{01} \approx \frac{\sqrt{8 E_J E_C} - E_C}{\hbar}$$

The charge dispersion—the peak-to-peak variation of energy levels with offset charge $n_g$—decays exponentially with $\sqrt{E_J / E_C}$:
$$\epsilon_m \approx (-1)^m E_C \frac{2^{4m+5}}{m!} \sqrt{\frac{2}{\pi}} \left( \frac{E_J}{2 E_C} \right)^{\frac{m}{2} + \frac{3}{4}} \exp\left( -\sqrt{\frac{8 E_J}{E_C}} \right)$$

For $E_J / E_C = 70$, $\epsilon_1 \sim 1\text{ kHz} \ll \omega_{01} \sim 5\text{ GHz}$, rendering the qubit essentially immune to low-frequency charge noise.

### 2.2 Anharmonicity and Multi-Level Truncation
The transmon anharmonicity $\alpha$ measures the difference between successive transition frequencies:
$$\alpha = \omega_{12} - \omega_{01} \approx -\frac{E_C}{\hbar} < 0$$
This negative anharmonicity ($\alpha \sim -200\text{ to }-300\text{ MHz}$) ensures that Gaussian or DRAG-corrected microwave control pulses tuned to $\omega_{01}$ do not resonantly drive transitions into the second excited state $|2\rangle$.

### 2.3 The Jaynes-Cummings Dispersive Hamiltonian
When the transmon is capacitively coupled to a transmission line resonator of fundamental frequency $\omega_r$ with coupling strength $g$, and detuning $\Delta = \omega_{01} - \omega_r \gg g$, the interaction Hamiltonian in the dispersive frame is:

$$\hat{H}_{\text{disp}} \approx \hbar \omega_r \hat{a}^\dagger \hat{a} + \frac{\hbar \omega_{01}}{2} \hat{\sigma}_z + \hbar \chi \hat{a}^\dagger \hat{a} \hat{\sigma}_z$$

where the state-dependent dispersive cavity pull $\chi$ is given by:
$$\chi \approx \frac{g^2}{\Delta} \frac{\alpha}{\Delta + \alpha}$$

Measuring the transmission phase shift or resonance frequency of the readout cavity ($\omega_r \pm \chi$) yields a quantum non-demolition (QND) readout of the qubit computational state without destroying quantum coherence.

---

## 3. Industrial Hardware Engineering: Ultra-Coherent 3D Titanium Nitride Transmon Array (V16-PROD-02)

To minimize two-level system interface dielectric loss and prolong $T_1$ relaxation times, epitaxially grown titanium nitride films on high-resistivity silicon substrates are fabricated.

### Bill of Materials (BOM) — V16-PROD-02

| Component ID | Part Description | Material Grade | Technical Parameter |
| :--- | :--- | :--- | :--- |
| **QNT-SUB-01** | High-Resistivity Float-Zone Silicon Substrate | High-Purity Silicon (Float Zone, Intrinsic) | Resistivity $\rho > 20,000\ \Omega\cdot\text{cm}$, substrate loss $\tan\delta < 2 \times 10^{-7}$ |
| **QNT-SUP-02** | Superconducting Epitaxial Resonator Metallization | Stoichiometric Titanium Nitride (TiN) | Critical temp $T_c \approx 4.5\text{ K}$, internal quality factor $Q_i > 2 \times 10^6$ at single photon |
| **QNT-JJ-03** | Sub-Micron Josephson Junction Bilayer | Dolan-Bridge Shadow-Evaporated $\text{Al}/\text{AlO}_x/\text{Al}$ | Junction area $150 \times 150\text{ nm}^2$, critical current $I_c = 25\text{ nA} \pm 2\%$ |
| **QNT-ATT-04** | Cryogenic Non-Magnetic Attenuator Array | Nichrome Thin-Film on Copper Housing | Attenuation: $20\text{ dB}$ on $10\text{ mK}$ stage, $10\text{ dB}$ on $100\text{ mK}$, $20\text{ dB}$ on $4\text{ K}$ |

---
*Stratum Research Group — Monograph Volume XVI Tome 11*
