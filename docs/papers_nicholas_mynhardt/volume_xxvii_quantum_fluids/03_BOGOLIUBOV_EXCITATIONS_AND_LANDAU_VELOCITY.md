# Volume XXVII: Quantum Fluids and Superfluid Hydrodynamics
## Chapter 3: Bogoliubov Excitations, Phonon-Roton Dispersion, and Critical Landau Velocity

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Classification:** Theoretical Condensed Matter Physics / Quantum Fluids / Superfluid Breakdown  
**Date:** November 2026  

---

### Abstract
We present a rigorous microscopic and field-theoretic derivation of elementary excitations in quantum Bose fluids, focusing on weakly interacting Bose-Einstein condensates and strongly correlated superfluid $^4\text{He}$. Starting from the second-quantized Hamiltonian with short-range contact interactions, we execute the Bogoliubov canonical transformation, deriving the gapless linear phonon spectrum at long wavelengths with sound speed $c_s = \sqrt{g\rho_0/m}$. We incorporate Feynman's single-mode approximation to evaluate the full static structure factor $S(k)$, explaining the origin of the characteristic non-monotonic roton minimum at $p_0 \approx 1.9\text{ Å}^{-1}$ with roton energy gap $\Delta \approx 8.6\text{ K}$. Finally, we formulate Landau’s kinematic criterion for superfluid dissipation: by establishing Galilean invariance for an impurity moving through the condensate, we prove that the critical velocity for spontaneous quasiparticle emission is strictly governed by $v_c = \min_p [\epsilon(p)/p] = \Delta/p_0 \approx 58\text{ m/s}$, explaining the failure of classical Navier-Stokes drag below $v_c$.

---

### 1. The Bogoliubov Hamiltonian and Canonical Transformation
Consider a dilute gas of bosons of mass $m$ interacting via a two-body contact potential $V(\vec{r}-\vec{r}') = g \delta(\vec{r}-\vec{r}')$, where $g = 4\pi \hbar^2 a_s / m$ and $a_s > 0$ is the $s$-wave scattering length:
$$\mathcal{H} = \sum_{\vec{p}} \frac{p^2}{2m} a_{\vec{p}}^\dagger a_{\vec{p}} + \frac{g}{2\Omega} \sum_{\vec{p}, \vec{q}, \vec{k}} a_{\vec{p}+\vec{k}}^\dagger a_{\vec{q}-\vec{k}}^\dagger a_{\vec{q}} a_{\vec{p}}.$$
Assuming macroscopic condensate occupation $N_0 \gg 1$ in the zero-momentum mode $\vec{p} = 0$, we substitute $a_0 \approx a_0^\dagger \approx \sqrt{N_0}$. Keeping terms quadratic in non-condensate operators ($\vec{p} \ne 0$) and setting $\mu = g \rho_0$ with density $\rho_0 = N_0/\Omega$:
$$\mathcal{H}_{\text{Bog}} = E_0 + \sum_{\vec{p} \ne 0} \left[ \left( \frac{p^2}{2m} + g\rho_0 \right) a_{\vec{p}}^\dagger a_{\vec{p}} + \frac{g\rho_0}{2} (a_{\vec{p}}^\dagger a_{-\vec{p}}^\dagger + a_{\vec{p}} a_{-\vec{p}}) \right].$$
We diagonalize the quadratic form using the Bogoliubov canonical transformation:
$$a_{\vec{p}} = u_p \alpha_{\vec{p}} - v_p \alpha_{-\vec{p}}^\dagger, \quad a_{\vec{p}}^\dagger = u_p \alpha_{\vec{p}}^\dagger - v_p \alpha_{-\vec{p}},$$
where the real coefficients satisfy $u_p^2 - v_p^2 = 1$ to preserve bosonic commutation relations $[\alpha_{\vec{p}}, \alpha_{\vec{q}}^\dagger] = \delta_{\vec{p}\vec{q}}$.
Setting $2 u_p v_p (\frac{p^2}{2m} + g\rho_0) - g\rho_0 (u_p^2 + v_p^2) = 0$ yields:
$$u_p^2, v_p^2 = \frac{1}{2} \left( \frac{\frac{p^2}{2m} + g\rho_0}{\epsilon(p)} \pm 1 \right),$$
and the Hamiltonian reduces to non-interacting quasiparticles:
$$\mathcal{H}_{\text{Bog}} = E_{\text{ground}} + \sum_{\vec{p} \ne 0} \epsilon(p) \alpha_{\vec{p}}^\dagger \alpha_{\vec{p}},$$
with the Bogoliubov dispersion relation:
$$\epsilon(p) = \sqrt{\frac{p^2}{2m} \left( \frac{p^2}{2m} + 2 g \rho_0 \right)}.$$
At low momenta ($p \ll \hbar / \xi = \sqrt{2m g \rho_0}$), the dispersion is linear:
$$\epsilon(p) \approx c_s p, \quad c_s = \sqrt{\frac{g\rho_0}{m}} = \sqrt{\frac{4\pi \hbar^2 a_s \rho_0}{m^2}},$$
corresponding to collective acoustic phonons. At high momenta ($p \gg \hbar / \xi$), it recovers free-particle dispersion:
$$\epsilon(p) \approx \frac{p^2}{2m} + g\rho_0.$$

---

### 2. Feynman Single-Mode Approximation & The Roton Minimum
In liquid $^4\text{He}$, strong atomic correlations and short-range repulsive cores induce pronounced local ordering (liquid coordination shell). According to Feynman’s relation, the excitation spectrum is uniquely linked to the experimentally measurable static structure factor $S(k)$:
$$\epsilon(k) = \frac{\hbar^2 k^2}{2m S(k)}.$$
At $k_0 \approx 1.9\text{ Å}^{-1}$, X-ray and neutron scattering reveal a prominent diffraction peak in $S(k)$ reflecting nearest-neighbor atomic packing. Consequently, $\epsilon(k)$ exhibits a deep local minimum: the **roton minimum**.
In the vicinity of $p_0 = \hbar k_0$, the dispersion is parameterized by the Landau-Feynman roton form:
$$\epsilon_{\text{roton}}(p) = \Delta + \frac{(p - p_0)^2}{2\mu_{\text{eff}}},$$
where $\Delta / k_B \approx 8.6\text{ K}$ is the roton energy gap, $p_0 / \hbar \approx 1.92\text{ Å}^{-1}$, and $\mu_{\text{eff}} \approx 0.16 m_4$ is the effective roton mass.

---

### 3. Landau’s Superfluid Critical Velocity Criterion
Consider an impurity object of mass $M$ moving with initial velocity $\vec{v}$ through a superfluid at zero temperature. Suppose the object creates a single elementary excitation of momentum $\vec{p}$ and energy $\epsilon(p)$, resulting in final velocity $\vec{v}'$.
By conservation of momentum and energy:
$$M \vec{v} = M \vec{v}' + \vec{p} \implies \vec{v}' = \vec{v} - \frac{\vec{p}}{M},$$
$$\frac{1}{2} M v^2 = \frac{1}{2} M v'^2 + \epsilon(p) = \frac{1}{2} M \left( \vec{v} - \frac{\vec{p}}{M} \right)^2 + \epsilon(p) = \frac{1}{2} M v^2 - \vec{v} \cdot \vec{p} + \frac{p^2}{2M} + \epsilon(p).$$
In the macroscopic limit $M \to \infty$ ($p^2 / 2M \to 0$):
$$\vec{v} \cdot \vec{p} = \epsilon(p) \implies v \cos\theta = \frac{\epsilon(p)}{p}.$$
Because $\cos\theta \le 1$, spontaneous excitation creation is kinematically forbidden unless the velocity exceeds the **Landau critical velocity**:
$$v_c = \min_p \left( \frac{\epsilon(p)}{p} \right).$$
Evaluating $v_c$ across the excitation branches:
1. For linear phonons: $\epsilon(p)/p = c_s \approx 238\text{ m/s}$.
2. For rotons: $\epsilon(p)/p$ reaches a sharp minimum at the tangent from the origin to the roton dip:
$$v_c = \frac{\Delta}{p_0} \approx \frac{8.6\text{ K} \times 1.38 \times 10^{-23}\text{ J/K}}{1.92 \times 10^{10}\text{ m}^{-1} \times 1.054 \times 10^{-34}\text{ J}\cdot\text{s}} \approx 58\text{ m/s}.$$
For any flow velocity $v < v_c$, energy and momentum conservation strictly prevent dissipation, guaranteeing persistent, frictionless supercurrents.
