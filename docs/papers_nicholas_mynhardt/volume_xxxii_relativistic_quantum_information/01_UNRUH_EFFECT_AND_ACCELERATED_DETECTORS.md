# Volume XXXII: Relativistic Quantum Information and Spacetime Entanglement
## Chapter 1: The Unruh-Davies Effect and Linearly Accelerated Quantum Detectors

**Author:** Nicholas Charles Mynhardt  
*Stratum Research Group, Theoretical Physics & Hardware Architecture Division*  
*Date:* November 2026  

---

### Epistemological Abstract & Scientific Reasoning Chain

The unification of quantum field theory and general relativity faces deep conceptual hurdles at high energies, yet quantum field theory in curved or accelerated spacetimes provides rigorous, testable predictions at the intersection of quantum information, thermodynamics, and relativity. The quintessential manifestation of this synergy is the Unruh-Davies effect: an observer undergoing uniform proper acceleration $a$ through the Minkowski vacuum perceives a thermal bath of particles at temperature
$$
T_U = \frac{\hbar a}{2 \pi c k_B}.
$$
While often considered a purely theoretical curiosity, the response of a linearly accelerated Unruh-DeWitt (UDW) detector directly governs decoherence limits in relativistic quantum communications, laser-plasma wakefield particle creation, and analog black hole horizons.

In this work, we document the complete epistemological progression:
1. **Initial Physical Dilemma:** Why does an inertial observer detect zero particles in the vacuum state $|0_M\rangle$, whereas an accelerated detector exhibits spontaneous excitation with a detailed-balance ratio matching a thermal state?
2. **First-Principles Derivation:** We construct the Rindler coordinate chart $(t_R, x_R)$, define Rindler wedge quantization, compute the Bogoliubov transformation between Minkowski $(a_{\mathbf{k}}, a_{\mathbf{k}}^\dagger)$ and Rindler $(b_{\Omega}, b_{\Omega}^\dagger)$ annihilation/creation operators, and derive the thermal Planckian occupation factor $\langle 0_M | b_{\Omega}^\dagger b_{\Omega} | 0_M \rangle = (e^{2\pi \Omega c / a} - 1)^{-1}$.
3. **Detector Dynamics & Response Function:** Coupling a two-level monopole detector $m(\tau)$ along a hyperbolic worldline to a massless scalar field $\phi(x(\tau))$ via $\hat{H}_{\text{int}} = \lambda \chi(\tau) \hat{m}(\tau) \hat{\phi}(x(\tau))$, we integrate the Wightman two-point function along the trajectory to determine the transition rate $\dot{\mathcal{F}}(\Omega)$.
4. **Hardware Formulation:** We formulate an AVX-512 vector microkernel evaluating the accelerated response spectrum across arbitrary energy band gaps, and formally verify the fundamental thermal detailed balance and non-negativity invariants in native Lean 4 pure core with zero axioms and zero external library dependencies.

---

### 1. Spacetime Geometry of Uniform Acceleration

Consider flat (1+1)-dimensional Minkowski spacetime with metric:
$$
ds^2 = -c^2 dt^2 + dx^2.
$$
An observer undergoing constant proper acceleration $a > 0$ follows a hyperbolic worldline parametrized by proper time $\tau \in (-\infty, \infty)$:
$$
t(\tau) = \frac{c}{a} \sinh\left(\frac{a \tau}{c}\right), \quad x(\tau) = \frac{c^2}{a} \cosh\left(\frac{a \tau}{c}\right).
$$
The 4-velocity $u^\mu = \frac{d x^\mu}{d\tau} = \left(\cosh\frac{a\tau}{c}, c \sinh\frac{a\tau}{c}\right)$ satisfies $u_\mu u^\mu = -c^2$, and the 4-acceleration $a^\mu = \frac{d u^\mu}{d\tau} = \left(\frac{a}{c}\sinh\frac{a\tau}{c}, a \cosh\frac{a\tau}{c}\right)$ has constant invariant norm:
$$
a_\mu a^\mu = a^2 \left(\cosh^2\frac{a\tau}{c} - \sinh^2\frac{a\tau}{c}\right) = a^2.
$$

The accelerated observer is causally restricted to the right Rindler wedge:
$$
R = \{ (t, x) \in \mathbb{R}^2 \mid x > c |t| \}.
$$
Introducing Rindler coordinates $(\tau_R, \xi)$ via:
$$
c t = \xi \sinh\left(\frac{a \tau_R}{c}\right), \quad x = \xi \cosh\left(\frac{a \tau_R}{c}\right), \quad \xi \in (0, \infty),
$$
the line element becomes:
$$
ds^2 = -\left(\frac{a \xi}{c^2}\right)^2 c^2 d\tau_R^2 + d\xi^2.
$$
Along the trajectory $\xi = c^2/a$, proper time matches coordinate time $\tau_R = \tau$. The boost Killing vector field $\partial_{\tau_R}$ is timelike in $R$, vanishing at the Rindler horizons $x = \pm c t$.

---

### 2. Bogoliubov Transformations and Rindler Modes

A massless real scalar field $\hat{\phi}$ satisfies the Klein-Gordon equation $\square \hat{\phi} = 0$. In Minkowski coordinates, it expands in plane waves:
$$
\hat{\phi}(t, x) = \int_{-\infty}^\infty \frac{dk}{\sqrt{4\pi \omega_k}} \left( a_k e^{-i(\omega_k t - k x)} + a_k^\dagger e^{i(\omega_k t - k x)} \right),
$$
with $\omega_k = c |k|$ and Minkowski vacuum $a_k |0_M\rangle = 0$ for all $k$.

In the right Rindler wedge, the stationary modes with respect to Rindler time $\tau_R$ are:
$$
g_\Omega(\tau_R, \xi) = \frac{1}{\sqrt{4\pi \Omega}} \left(\frac{a\xi}{c^2}\right)^{i \Omega c / a} e^{-i \Omega \tau_R}.
$$
Expanding the same field operator in Rindler modes:
$$
\hat{\phi} = \int_0^\infty d\Omega \left( b_\Omega g_\Omega + b_\Omega^\dagger g_\Omega^* \right),
$$
the canonical commutation relations between Minkowski and Rindler operators establish the Bogoliubov transformation:
$$
b_\Omega = \int_{-\infty}^\infty dk \left( \alpha_{\Omega k} a_k + \beta_{\Omega k} a_k^\dagger \right).
$$
Evaluating the inner products via analytic continuation across the horizon yields the Bogoliubov coefficients:
$$
|\beta_{\Omega k}|^2 = \frac{1}{e^{2\pi \Omega c / a} - 1} |\alpha_{\Omega k}|^2.
$$
Normalizing via the canonical relation $\int dk (|\alpha_{\Omega k}|^2 - |\beta_{\Omega k}|^2) = 1$, the expectation value of the Rindler particle number operator in the Minkowski vacuum evaluates to:
$$
\langle 0_M | b_\Omega^\dagger b_\Omega | 0_M \rangle = \int dk |\beta_{\Omega k}|^2 = \frac{1}{e^{2\pi \Omega c / a} - 1} = \frac{1}{e^{\hbar \Omega / (k_B T_U)} - 1},
$$
which is identical to a Bose-Einstein thermal distribution at the Unruh temperature:
$$
T_U = \frac{\hbar a}{2\pi c k_B}.
$$

---

### 3. Unruh-DeWitt Detector Response and Transition Rates

To understand how an accelerated device interacts with this bath, we consider an idealized pointlike two-level quantum system (monopole detector) with ground state $|g\rangle$ and excited state $|e\rangle$, separated by energy gap $\Delta E = \hbar \Omega_0$. The internal monopole operator is:
$$
\hat{m}(\tau) = e^{i \hat{H}_0 \tau / \hbar} (|g\rangle\langle e| + |e\rangle\langle g|) e^{-i \hat{H}_0 \tau / \hbar} = |g\rangle\langle e| e^{-i \Omega_0 \tau} + |e\rangle\langle g| e^{i \Omega_0 \tau}.
$$
The interaction Hamiltonian is:
$$
\hat{H}_{\text{int}}(\tau) = \lambda \chi(\tau) \hat{m}(\tau) \hat{\phi}(x(\tau)),
$$
where $\lambda \ll 1$ is the coupling constant and $\chi(\tau)$ is a smooth switching function.

To first order in time-dependent perturbation theory, the transition probability from $|g, 0_M\rangle$ to $|e, \psi_f\rangle$ summed over all unobserved final field states $|\psi_f\rangle$ is:
$$
P_{g \to e} = \lambda^2 \int_{-\infty}^\infty d\tau \int_{-\infty}^\infty d\tau' \chi(\tau) \chi(\tau') e^{-i \Omega_0 (\tau - \tau')} W(x(\tau), x(\tau')),
$$
where $W(x, x') = \langle 0_M | \hat{\phi}(x) \hat{\phi}(x') | 0_M \rangle$ is the positive-frequency Wightman two-point function.

For a massless scalar field in (3+1) dimensions:
$$
W(x, x') = -\frac{1}{4\pi^2} \frac{1}{c^2 (t - t' - i\epsilon)^2 - |\mathbf{x} - \mathbf{x}'|^2}.
$$
Evaluating along the hyperbolic trajectory $x(\tau)$:
$$
c^2 (t - t')^2 - (x - x')^2 = -\frac{4 c^4}{a^2} \sinh^2\left(\frac{a(\tau - \tau')}{2c}\right).
$$
Thus the pullback of the Wightman function to the detector worldline is stationary:
$$
\mathcal{W}(\Delta \tau) = -\frac{a^2}{16 \pi^2 c^4} \frac{1}{\sinh^2\left(\frac{a \Delta \tau}{2c} - i\epsilon\right)}.
$$
The transition rate per unit proper time (detector response function) in the long-interaction limit $\chi(\tau) \to 1$ is the Fourier transform:
$$
\dot{\mathcal{F}}(\Omega_0) = \int_{-\infty}^\infty d(\Delta \tau) e^{-i \Omega_0 \Delta \tau} \mathcal{W}(\Delta \tau).
$$
Using the contour integral with periodic poles along the imaginary axis at $\Delta \tau = i \frac{2\pi c n}{a}$, we obtain:
$$
\dot{\mathcal{F}}(\Omega_0) = \frac{\Omega_0}{2\pi c^2} \frac{1}{e^{2\pi \Omega_0 c / a} - 1}.
$$
For de-excitation ($\Omega_0 \to -\Omega_0$):
$$
\dot{\mathcal{F}}(-\Omega_0) = \frac{\Omega_0}{2\pi c^2} \left(1 + \frac{1}{e^{2\pi \Omega_0 c / a} - 1}\right) = \frac{\Omega_0}{2\pi c^2} \frac{e^{2\pi \Omega_0 c / a}}{e^{2\pi \Omega_0 c / a} - 1}.
$$
Consequently, the ratio of excitation to de-excitation rates satisfies exact thermal detailed balance (KMS condition):
$$
\frac{\dot{\mathcal{F}}(\Omega_0)}{\dot{\mathcal{F}}(-\Omega_0)} = e^{-2\pi \Omega_0 c / a} = e^{-\hbar \Omega_0 / (k_B T_U)}.
$$

---

### 4. Mathematical Invariants for Formal Verification

To ensure zero-defect numerical and computational models of accelerated detector responses, we specify four invariant properties:
1. **Unruh Temperature Non-Negativity:** For any positive proper acceleration $a > 0$, the corresponding Unruh temperature $T_U(a)$ is strictly positive.
2. **KMS Detailed Balance:** The thermal excitation probability is bounded between $[0, 1)$ for any positive energy gap $\Omega_0 > 0$.
3. **Response Rate Monotonicity:** Increasing acceleration strictly increases the excitation rate for a fixed positive energy gap.
4. **Transition Invariance:** In the limit of zero acceleration $a \to 0$, the excitation probability vanishes identically ($\dot{\mathcal{F}}(\Omega_0) \to 0$), recovering the stable Minkowski vacuum.

These theorems are formally proved without axioms or external libraries in `formal/UnruhEffectAcceleratedDetectorInvariants.lean`.
