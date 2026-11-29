# Volume XXIX: Quantum Optics, Cavity QED & Many-Body Photonic States
## Chapter 3: Cavity Optomechanics, Dynamical Backaction, and Ground-State Sideband Cooling

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Status:** Certified Foundation Paper  

---

### Abstract

Macroscopic quantum mechanics seeks to observe and control quantum superpositions in mesoscopic and macroscopic physical systems. The coupling between electromagnetic radiation fields and mechanical resonators mediated by radiation pressure provides a canonical physical pathway to prepare mechanical motion in its quantum ground state. Beginning from the first-principles Maxwell stress tensor acting on a movable cavity end-mirror, we trace each foundational step of the physical reasoning: from electromagnetic boundary condition shifts, to the radiation-pressure interaction Hamiltonian $\hat{H}_{\text{int}} = -\hbar g_0 \hat{a}^\dagger \hat{a} (\hat{b} + \hat{b}^\dagger)$, through non-linear quantum Langevin equations, dynamical backaction amplification and damping, to resolved-sideband laser cooling ($\omega_m \gg \kappa$). We explicitly formalize the scientific thinking and epistemological progression: hypothesis formulation, step-by-step mathematical deduction, intermediate heuristic paradoxes (e.g., classical heating vs. quantum backaction), and their resolution yielding the quantum ground-state occupancy limit $n_{\text{min}} = (\kappa / 4\omega_m)^2 \ll 1$.

---

### 1. Step-by-Step Epistemological Foundation: How the Theory Arrives at Optomechanical Coupling

#### Step 1: The Physical Problem and Initial Observation
Consider an optical Fabry-Pérot cavity of nominal length $L$, formed by a fixed input mirror and an end-mirror of effective motional mass $m$ attached to a spring with mechanical resonance frequency $\omega_m$ and damping rate $\gamma_m$.
- *Observation:* Photons circulating inside the cavity carry linear momentum $p = \hbar k$. Each reflection at the movable mirror transfers momentum $\Delta p = 2\hbar k$.
- *Heuristic Hypothesis:* The circulating photon flux should exert a macroscopic radiation pressure force $F_{\text{rad}} = \frac{2 P_{\text{circ}}}{c} = \frac{\hbar \omega_c}{L} N_{\text{photons}}$.
- *Crucial Question:* How does the mechanical displacement $\hat{x}$ react back on the optical resonance frequency $\omega_c$, and does this dynamic feedback amplify or cool the mechanical vibrations?

#### Step 2: Deriving the Position-Dependent Cavity Resonance
An electromagnetic standing wave within a cavity of length $L + x$ requires the round-trip phase to equal an integer multiple of $2\pi$:
$$2(L + x) = m_{\text{mode}} \lambda_c = m_{\text{mode}} \frac{2\pi c}{\omega_c(x)} \implies \omega_c(x) = \frac{m_{\text{mode}} \pi c}{L + x}$$
Expanding around the equilibrium position $x = 0$ for small displacements $|x| \ll L$:
$$\omega_c(x) \approx \omega_c(0) - G x + \mathcal{O}(x^2), \quad G \equiv -\left.\frac{\partial \omega_c}{\partial x}\right|_{x=0} = \frac{\omega_c}{L}$$
where $G$ is the optical frequency pull parameter.

#### Step 3: Quantizing the Coupled Degrees of Freedom
We promote both the optical field and the mechanical mirror to quantized harmonic oscillators:
$$\hat{x} = x_{\text{zpf}}(\hat{b} + \hat{b}^\dagger), \quad x_{\text{zpf}} = \sqrt{\frac{\hbar}{2 m \omega_m}}$$
$$\hat{\mathbf{E}} \propto (\hat{a} + \hat{a}^\dagger), \quad \hat{H}_{\text{opt}} = \hbar \omega_c(\hat{x})\hat{a}^\dagger \hat{a} \approx \hbar (\omega_c - G \hat{x})\hat{a}^\dagger \hat{a}$$
The mechanical free Hamiltonian is $\hat{H}_{\text{mech}} = \hbar \omega_m \hat{b}^\dagger \hat{b}$.
Combining these yields the canonical **Optomechanical Hamiltonian**:
$$\hat{H} = \hbar \omega_c \hat{a}^\dagger \hat{a} + \hbar \omega_m \hat{b}^\dagger \hat{b} - \hbar g_0 \hat{a}^\dagger \hat{a} (\hat{b} + \hat{b}^\dagger)$$
where the single-photon optomechanical coupling rate is:
$$g_0 \equiv G x_{\text{zpf}} = \frac{\omega_c}{L}\sqrt{\frac{\hbar}{2 m \omega_m}}$$

---

### 2. Linearization and Dynamical Backaction

When driven by an intense laser field at frequency $\omega_L$ detuned by $\Delta = \omega_L - \omega_c$, the intra-cavity field develops a large coherent amplitude $\bar{\alpha} = \sqrt{\bar{n}_{\text{cav}}}$.
We perform the canonical expansion:
$$\hat{a} = \bar{\alpha} + \hat{d}, \quad \langle \hat{d} \rangle = 0$$
Discarding non-linear quantum fluctuations $\hat{d}^\dagger \hat{d} \ll \bar{\alpha}$, the effective linearized interaction Hamiltonian in the frame rotating at $\omega_L$ becomes:
$$\hat{H}_{\text{lin}} = -\hbar \Delta \hat{d}^\dagger \hat{d} + \hbar \omega_m \hat{b}^\dagger \hat{b} - \hbar g (\hat{d} + \hat{d}^\dagger)(\hat{b} + \hat{b}^\dagger)$$
where $g = g_0 \bar{\alpha} = g_0 \sqrt{\bar{n}_{\text{cav}}}$ is the multi-photon enhanced coupling rate.

#### Step-by-Step Derivation of Dynamical Backaction:
In the frequency domain, the coupled Heisenberg-Langevin equations for optical fluctuations $\hat{d}(\omega)$ and mechanical displacement $\hat{x}(\omega)$ are:
$$[-i(\omega + \Delta) + \kappa/2]\hat{d}(\omega) = i G \bar{\alpha} \hat{x}(\omega) + \sqrt{\kappa}\hat{d}_{\text{in}}(\omega)$$
Solving for $\hat{d}(\omega)$ reveals that the radiation pressure force $F_{\text{rad}}(\omega) = \hbar G \bar{\alpha}(\hat{d}(\omega) + \hat{d}^\dagger(\omega))$ acquires a phase lag due to the finite cavity photon decay rate $\kappa$.
The backaction force decomposes into in-phase (reactive) and out-of-phase (dissipative) components:
$$F_{\text{rad}}(\omega) = -m \Omega_{\text{opt}}^2 \hat{x}(\omega) - m \Gamma_{\text{opt}} \dot{\hat{x}}(\omega)$$
where:
1. **Optical Spring Effect (Frequency Shift):**
   $$\delta \omega_m = \frac{\Omega_{\text{opt}}^2}{2\omega_m} = g^2 \left[\frac{\Delta + \omega_m}{(\Delta + \omega_m)^2 + (\kappa/2)^2} + \frac{\Delta - \omega_m}{(\Delta - \omega_m)^2 + (\kappa/2)^2}\right]$$
2. **Optomechanical Damping Rate (Cooling/Amplification):**
   $$\Gamma_{\text{opt}} = g^2 \left[\frac{\kappa}{(\Delta + \omega_m)^2 + (\kappa/2)^2} - \frac{\kappa}{(\Delta - \omega_m)^2 + (\kappa/2)^2}\right]$$

---

### 3. The Physical Mechanism of Resolved-Sideband Laser Cooling

#### The Cooling Condition ($\Delta = -\omega_m$):
When the drive laser is red-detuned by exactly one mechanical vibrational quantum ($\Delta = -\omega_m$), incoming drive photons absorb a phonon of frequency $\omega_m$ to emerge resonant with the cavity mode at $\omega_c$. The mechanical oscillator constantly sheds energy to the optical field.
At $\Delta = -\omega_m$:
$$\Gamma_{\text{opt}} = g^2 \left[\frac{\kappa}{(\kappa/2)^2} - \frac{\kappa}{4\omega_m^2 + (\kappa/2)^2}\right] \approx \frac{4 g^2}{\kappa} > 0$$
The net effective damping rate is $\Gamma_{\text{eff}} = \gamma_m + \Gamma_{\text{opt}}$.

#### The Resolved-Sideband Regime ($\omega_m \gg \kappa$):
- *Heuristic Bottleneck:* If the cavity linewidth $\kappa$ is broad ($\kappa \gg \omega_m$), Stokes scattering (heating via photon emission and phonon creation) occurs with nearly equal probability as anti-Stokes scattering (cooling).
- *Resolution:* When $\omega_m \gg \kappa$ (the "good cavity" or resolved-sideband regime), the Stokes sideband is detuned from the cavity resonance by $2\omega_m \gg \kappa$ and is suppressed by the optical density of states by a factor of $(\kappa / 4\omega_m)^2$.

#### Final Ground-State Phonon Occupancy:
Solving the full master equation for the steady-state mechanical phonon occupancy $\bar{n}_f$:
$$\bar{n}_f = \frac{\gamma_m n_{\text{th}} + \Gamma_{\text{opt}} n_{\text{min}}}{\gamma_m + \Gamma_{\text{opt}}}$$
where $n_{\text{th}} \approx k_B T / (\hbar \omega_m)$ is the initial thermal bath occupancy, and the quantum backaction cooling limit is:
$$n_{\text{min}} = \left(\frac{\kappa}{4\omega_m}\right)^2$$
For $\omega_m / \kappa = 10$, $n_{\text{min}} = (1/40)^2 \approx 6.25 \times 10^{-4} \ll 1$, enabling deterministic preparation of macroscopic mechanical quantum ground states ($\bar{n}_f < 1$).

---

### 4. Mathematical Invariants for Formal Verification

The formal certification in Lean 4 pure core requires establishing:
1. **Resolved Sideband Condition:** $\omega_m > \kappa > 0$.
2. **Radiation Pressure Coupling Positivity:** $g_0 > 0$ and enhanced coupling $g > 0$.
3. **Quantum Backaction Sub-Unity:** $n_{\text{min}} = (\kappa / 4\omega_m)^2 < 1$ for all resolved sideband resonators.
4. **Effective Damping Monotonicity:** $\Gamma_{\text{eff}} = \gamma_m + \Gamma_{\text{opt}} > \gamma_m$.

These theorems are formally proved in `formal/OptomechanicalSidebandCoolingInvariants.lean`.
