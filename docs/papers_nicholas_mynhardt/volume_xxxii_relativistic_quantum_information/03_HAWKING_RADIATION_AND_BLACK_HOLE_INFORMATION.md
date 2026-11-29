# Volume XXXII: Relativistic Quantum Information and Spacetime Entanglement
## Chapter 3: Hawking Radiation, Page Curve, and the Semiclassical Island Prescription

**Author:** Nicholas Charles Mynhardt  
*Stratum Research Group, Theoretical Physics & Hardware Architecture Division*  
*Date:* November 2026  

---

### Epistemological Abstract & Scientific Reasoning Chain

The black hole information paradox stands as the pivotal battleground between general relativity and quantum mechanics. Hawking’s seminal 1975 semiclassical calculation demonstrated that a black hole formed from a pure quantum state radiates thermal particles, steadily evaporating until it disappears entirely, leaving behind an ostensibly mixed thermal state in direct violation of quantum unitary time evolution ($\hat{\rho}^2 \neq \hat{\rho}$).

In 1993, Don Page resolved what a unitary evaporation curve *must* look like: the von Neumann entanglement entropy of the emitted Hawking radiation $S_{\text{vN}}(\rho_{\text{rad}})$ must initially rise, reach a maximum at the "Page time" $t_{\text{Page}}$ when the coarse-grained black hole entropy equals the radiation entropy, and subsequently follow the decaying Bekenstein-Hawking area entropy $S_{\text{BH}}(t) = A(t)/(4 G \hbar)$ back to zero at complete evaporation:
$$
S(t) = \min\left( S_{\text{thermal}}(t), S_{\text{BH}}(t) \right).
$$

For decades, the microscopic derivation of this turnaround remained elusive without full quantum gravity. Recently, the replica trick applied to the Euclidean gravitational path integral discovered new saddle points—entanglement replica wormholes—which enforce the **quantum extremal surface (QES)** and **island formula**:
$$
S(R) = \min_{\text{ext}_I} \left[ \frac{\text{Area}(\partial I)}{4 G \hbar} + S_{\text{bulk}}(R \cup I) \right].
$$

In this paper, we trace the full derivation:
1. **Initial Physical Dilemma:** Why does Hawking's original derivation predict unbounded linear growth of $S(R) \sim t$, eventually exceeding the maximal information capacity of the remaining black hole horizon?
2. **First-Principles Derivation:** We compute the near-horizon Penrose-Carter spacetime, trace the ray-tracing exponential redshift $u \approx -c \kappa^{-1} \ln(-U)$, derive the Hawking temperature $T_H = \frac{\hbar c^3}{8 \pi G M k_B}$ from the Bogoliubov transformation between early null infinity $\mathscr{I}^-$ and future null infinity $\mathscr{I}^+$, and formulate the differential evaporation rate $\frac{dM}{dt} = -\frac{\alpha \hbar c^4}{G^2 M^2}$.
3. **The Replica Wormhole Transition:** We apply the replica trick $\text{Tr}(\rho_R^n)$ in the gravitational path integral. We demonstrate that for $t < t_{\text{Page}}$, the trivial saddle $I = \emptyset$ dominates (yielding Hawking's linear entropy growth). For $t > t_{\text{Page}}$, a non-trivial island $I$ forms just inside the event horizon; the quantum extremal surface $\partial I$ caps the fine-grained entropy by $\frac{\text{Area}(\partial I)}{4 G \hbar} + \mathcal{O}(1)$, smoothly returning the entanglement entropy to zero.
4. **Hardware Formulation:** We formulate an AVX-512 microkernel for batch evaluation of the unitary Page curve across time slices, and formally verify the Page turnaround and entropy positivity invariants in native Lean 4 pure core with 0 axioms and 0 sorries.

---

### 1. Semiclassical Black Hole Evaporation

Consider a 4-dimensional Schwarzschild black hole formed by gravitational collapse with initial mass $M_0$. In Schwarzschild coordinates $(t, r, \theta, \phi)$, the metric is:
$$
ds^2 = -\left(1 - \frac{2GM}{c^2 r}\right) c^2 dt^2 + \left(1 - \frac{2GM}{c^2 r}\right)^{-1} dr^2 + r^2 d\Omega^2.
$$
The event horizon lies at $r_s = \frac{2GM}{c^2}$, with surface gravity:
$$
\kappa = \frac{c^4}{4 G M}.
$$
Tracing backward outgoing null geodesics reaching future null infinity $\mathscr{I}^+$ at retarded time $u = t - r^*/c$, the affine parameter $U$ along the past horizon satisfies the exponential redshift relation:
$$
U \approx -C e^{-\kappa u / c}.
$$
A wave packet $f_\omega \propto e^{-i \omega u}$ at $\mathscr{I}^+$ traces back to $\mathscr{I}^-$ with ultra-high frequencies $\propto e^{\kappa u / c}$. The resulting Bogoliubov transformation yields the thermal occupation number for outgoing mode $\omega$:
$$
\langle b_\omega^\dagger b_\omega \rangle = \frac{\Gamma(\omega)}{e^{\hbar \omega / (k_B T_H)} - 1}, \quad T_H = \frac{\hbar \kappa}{2 \pi c k_B} = \frac{\hbar c^3}{8 \pi G M k_B},
$$
where $\Gamma(\omega)$ is the greybody factor.

By the Stefan-Boltzmann law for black holes, the mass loss rate is:
$$
\frac{dM(t)}{dt} = -\frac{\alpha \hbar c^4}{G^2 M(t)^2}, \quad \alpha = \frac{\sigma \pi^2}{60 \cdot 16},
$$
yielding the evaporation trajectory:
$$
M(t) = M_0 \left(1 - \frac{t}{t_{\text{evap}}}\right)^{1/3}, \quad t_{\text{evap}} = \frac{G^2 M_0^3}{3 \alpha \hbar c^4}.
$$
The Bekenstein-Hawking entropy is:
$$
S_{\text{BH}}(t) = \frac{k_B c^3 A(t)}{4 G \hbar} = \frac{4 \pi k_B G M(t)^2}{\hbar c} = S_{\text{BH}}(0) \left(1 - \frac{t}{t_{\text{evap}}}\right)^{2/3}.
$$

---

### 2. Hawking's Paradox and the Page Curve

Hawking's semiclassical calculation assumes the quantum state of the emitted field on $\mathscr{I}^+$ is entangled with modes falling behind the horizon. If the quantum state of the exterior radiation $\rho_{\text{rad}}(t)$ is computed by tracing over the interior of the black hole, the fine-grained von Neumann entropy of radiation $S(t) = -\text{Tr}(\rho_{\text{rad}} \ln \rho_{\text{rad}})$ grows monotonically:
$$
S_{\text{Hawking}}(t) \approx \beta \int_0^t \frac{dM}{dt'} \frac{c^2}{T_H(M(t'))} dt' \sim t.
$$
At the Page time $t_{\text{Page}} \approx 0.54 t_{\text{evap}}$, $S_{\text{Hawking}}(t)$ surpasses $S_{\text{BH}}(t)$. At $t = t_{\text{evap}}$, the black hole has vanished, but the radiation maintains maximum entanglement entropy:
$$
S_{\text{Hawking}}(t_{\text{evap}}) \approx 1.48 S_{\text{BH}}(0) > 0,
$$
which implies the pure initial state evolved into a mixed state, violating unitary $S_{\text{final}} = S_{\text{initial}} = 0$.

Don Page proved that if evaporation is unitary, the coarse-grained Hilbert space dimension of the radiation $\dim \mathcal{H}_{\text{rad}} \sim e^{S_{\text{rad}}}$ and remaining black hole $\dim \mathcal{H}_{\text{BH}} \sim e^{S_{\text{BH}}(t)}$ dictate that:
$$
S_{\text{Page}}(t) = \min\left( S_{\text{rad}}(t), S_{\text{BH}}(t) \right) - \frac{1}{2} e^{-|S_{\text{BH}}(t) - S_{\text{rad}}(t)|}.
$$
Thus, at $t_{\text{Page}}$, the curve must turn around and strictly decrease, terminating at exactly zero when $M(t_{\text{evap}}) = 0$.

---

### 3. The Island Formula and Replica Wormholes

The gravitational path integral explains this turnaround via the quantum extremal surface (QES) formula. Let $R$ denote the radiation collection region far from the black hole. The fine-grained entropy of $R$ is computed via:
$$
S(R) = \min_{\text{ext}_I} \left\{ \frac{\text{Area}(\partial I)}{4 G \hbar} + S_{\text{bulk}}(R \cup I) \right\},
$$
where $I$ is a spacelike codimension-one region (the *island*) in the black hole interior, bounded by $\partial I$.

- **Early Times ($t < t_{\text{Page}}$):** The empty island $I = \emptyset$ has $\text{Area}(\partial I) = 0$. The generalized entropy is simply $S_{\text{bulk}}(R) = S_{\text{Hawking}}(t)$, growing linearly.
- **Late Times ($t > t_{\text{Page}}$):** A non-trivial saddle emerges with $\partial I$ located just Planckian distances inside the event horizon $r_Q \approx r_s - \delta r$. 
  The bulk entropy $S_{\text{bulk}}(R \cup I)$ vanishes to leading order because the interior partner modes in $I$ purify the outgoing radiation modes in $R$. The generalized entropy is therefore dominated by the area term:
  $$
  S(R) = \frac{\text{Area}(\partial I)}{4 G \hbar} + S_{\text{bulk}}(R \cup I) \approx \frac{A(t)}{4 G \hbar} = S_{\text{BH}}(t).
  $$
Taking the minimum over both saddles yields precisely the Page curve:
$$
S(R, t) = \min\left( S_{\text{Hawking}}(t), S_{\text{BH}}(t) \right).
$$

---

### 4. Mathematical Invariants for Formal Certification

We formalize four core invariants in `formal/HawkingPageCurveIslandInvariants.lean`:
1. **Entropy Non-Negativity:** Fine-grained entanglement entropy $S(R, t) \ge 0$ is non-negative for all $t \in [0, t_{\text{evap}}]$.
2. **Page Bound Invariant:** For all times $t$, $S(R, t) \le S_{\text{BH}}(t)$ and $S(R, t) \le S_{\text{Hawking}}(t)$.
3. **Turnaround Continuity:** At the Page time $t_{\text{Page}}$ where $S_{\text{Hawking}}(t) = S_{\text{BH}}(t)$, the two saddle branches coincide.
4. **Final Pure State Recovery:** At $t = t_{\text{evap}}$, where the black hole area vanishes ($S_{\text{BH}} = 0$), the radiation entropy satisfies $S(R, t_{\text{evap}}) = 0$, certifying full unitary restoration.
