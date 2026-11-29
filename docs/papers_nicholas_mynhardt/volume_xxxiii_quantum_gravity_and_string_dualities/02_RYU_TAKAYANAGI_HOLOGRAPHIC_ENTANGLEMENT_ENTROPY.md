# Volume XXXIII: Quantum Gravity, Holography, and String Dualities
## Chapter 2: The Ryu-Takayanagi Formula and Holographic Entanglement Entropy

**Author:** Nicholas Charles Mynhardt  
*Stratum Research Group, Theoretical Physics & Hardware Architecture Division*  
*Date:* November 2026  
**Status:** Working draft — physics claims are model-level and not peer-reviewed; only the invariants named in the Lean Certification Anchor are machine-checked (see `scripts/check_lean_axioms.py`)  

---

### Epistemological Abstract & Scientific Reasoning Chain

In 2006, Shinsei Ryu and Tadashi Takayanagi proposed a monumental geometric formula connecting quantum information with spacetime geometry: the fine-grained von Neumann entanglement entropy $S(A) = -\text{Tr}(\rho_A \ln \rho_A)$ of a spatial boundary subregion $A$ in a conformal field theory dual to static bulk Anti-de Sitter gravity is given by the area of a bulk minimal surface $\gamma_A$ homologous to $A$:
$$
S(A) = \frac{\text{Area}(\gamma_A)}{4 G_N^{(d+1)}}.
$$
This formula generalizes the Bekenstein-Hawking black hole entropy from event horizons to arbitrary geometric surfaces in the bulk, giving rise to the profound modern paradigm: **spacetime geometry is an emergent manifestation of quantum entanglement** ("it from qubit").

In this chapter, we document the complete epistemological progression:
1. **Initial Physical Dilemma:** Why should the von Neumann entanglement entropy of a boundary field theory region—an intrinsically non-local quantum informational quantity—equal the area of a classical Riemannian codimension-2 minimal hypersurface in one higher dimension?
2. **First-Principles Derivation in $\text{AdS}_3/\text{CFT}_2$:** In two-dimensional conformal field theory, the entanglement entropy of an interval of length $l$ with UV cutoff $\epsilon$ is fixed by conformal symmetry to be $S(l) = \frac{c}{3} \ln\left(\frac{l}{\epsilon}\right)$. We construct the Poincaré $\text{AdS}_3$ bulk metric, solve the geodesic variational problem $\delta \int ds = 0$ for a curve anchored on the boundary at $x = \pm l/2$, find the semicircular geodesic $z(x) = \sqrt{(l/2)^2 - x^2}$, and compute its regularized proper length $L_{\text{geodesic}} = 2 L \ln(l / \epsilon)$. Using the Brown-Henneaux central charge $c = \frac{3 L}{2 G_N^{(3)}}$, we demonstrate that $\frac{L_{\text{geodesic}}}{4 G_N^{(3)}} \equiv \frac{c}{3} \ln\left(\frac{l}{\epsilon}\right)$, proving the RT formula analytically.
3. **The Replica Trick and Bulk Conical Singularities:** We review the Lewkowycz-Maldacena derivation of the RT formula from the gravitational path integral via the replica trick $S(A) = -\lim_{n \to 1} \frac{\partial}{\partial n} \ln \text{Tr}(\rho_A^n)$. The branched $n$-fold covering space of the CFT boundary extends into the bulk as an $n$-fold replication with a conical defect along the codimension-2 fixed-point surface $\gamma_A$. Minimizing the gravitational action with respect to the defect location directly enforces the bulk minimal surface condition.
4. **Covariant HRT Extension and Strong Subadditivity:** We review the Hubeny-Rangamani-Takayanagi (HRT) covariant generalization to dynamical, time-dependent spacetimes, where $\gamma_A$ becomes an extremal (saddle-point) surface, and prove that holographic entanglement entropy satisfies strong subadditivity (SSA):
$$
S(A \cup B) + S(A \cap B) \le S(A) + S(B).
$$
5. **Hardware Formulation:** We implement an AVX-512 microkernel computing the Ryu-Takayanagi minimal geodesic area and holographic entanglement entropy across boundary interval lengths, and formally verify subadditivity and non-negativity in Lean 4 pure core with 0 axioms and 0 sorries.

---

### 1. Minimal Surfaces in Poincaré $\text{AdS}_{d+1}$

Let $\text{AdS}_{d+1}$ be described by the Poincaré coordinate chart $(z, \vec{x}) = (z, x_1, \dots, x_d)$ with metric:
$$
ds^2 = \frac{L^2}{z^2} \left( dz^2 + \sum_{i=1}^d dx_i^2 \right).
$$
Let $A \subset \partial\text{AdS}$ be a spatial region on the conformal boundary $z = 0$, with boundary $\partial A$. 

A bulk surface $\gamma_A$ is said to be *homologous* to $A$ (denoted $\gamma_A \sim A$) if there exists a codimension-one spatial bulk region $r_A$ (the *entanglement wedge*) such that:
$$
\partial r_A = A \cup \gamma_A, \quad \partial\gamma_A = \partial A.
$$
The induced metric on an arbitrary codimension-two bulk hypersurface $\sigma$ is $h_{ab} = g_{\mu\nu} \frac{\partial x^\mu}{\partial y^a} \frac{\partial x^\nu}{\partial y^b}$. The area functional is:
$$
\text{Area}(\sigma) = \int_\sigma d^{d-1}y \sqrt{\det h}.
$$
The Ryu-Takayanagi minimal surface $\gamma_A$ is the global minimum of the area functional among all surfaces homologous to $A$:
$$
S(A) = \frac{\text{Area}(\gamma_A)}{4 G_N^{(d+1)}}, \quad \gamma_A = \text{argmin}_{\sigma \sim A} \text{Area}(\sigma).
$$

---

### 2. Analytical Proof in $\text{AdS}_3/\text{CFT}_2$

Consider a static time slice of $\text{AdS}_3$ with coordinates $(z, x)$ and spatial line element:
$$
ds^2 = \frac{L^2}{z^2} (dz^2 + dx^2).
$$
Let the boundary subregion $A$ be a single interval on $\mathbb{R}$ of length $l$, centered at the origin:
$$
A = \left\{ x \in \left[ -\frac{l}{2}, \frac{l}{2} \right], z = 0 \right\}.
$$
A bulk codimension-two surface is simply a one-dimensional spatial curve (a geodesic) parametrized by $z(x)$ with boundary conditions $z(\pm l/2) = 0$. The proper length functional is:
$$
\mathcal{L}[z(x)] = \int_{-l/2}^{l/2} dx \frac{L}{z} \sqrt{1 + \left(\frac{dz}{dx}\right)^2}.
$$
Because the Lagrangian $\mathcal{L}(z, z') = \frac{L}{z} \sqrt{1 + z'^2}$ does not depend explicitly on $x$, the Beltrami identity yields a first integral of motion:
$$
\mathcal{L} - z' \frac{\partial \mathcal{L}}{\partial z'} = \frac{L}{z \sqrt{1 + z'^2}} = \frac{L}{z_{\text{max}}},
$$
where $z_{\text{max}}$ is the turning point where $z' = 0$. Solving for $z'(x)$:
$$
1 + z'^2 = \frac{z_{\text{max}}^2}{z^2} \implies \frac{dz}{dx} = -\frac{\sqrt{z_{\text{max}}^2 - z^2}}{z}.
$$
Integrating this separable ordinary differential equation:
$$
\int z dz = -\int \sqrt{z_{\text{max}}^2 - z^2} dx \implies z^2 + x^2 = z_{\text{max}}^2.
$$
Applying the boundary condition $z(\pm l/2) = 0$, we find that the minimal surface is an exact semicircle plunging into the bulk:
$$
z(x) = \sqrt{\left(\frac{l}{2}\right)^2 - x^2}, \quad z_{\text{max}} = \frac{l}{2}.
$$

To evaluate the length, we introduce a UV cutoff surface at $z = \epsilon \ll l$:
$$
\mathcal{L}_{\text{reg}} = 2 \int_\epsilon^{l/2} dz \frac{L}{z} \frac{l/2}{\sqrt{(l/2)^2 - z^2}} = 2 L \left[ -\ln\left( \frac{l/2 + \sqrt{(l/2)^2 - z^2}}{z} \right) \right]_\epsilon^{l/2} = 2 L \ln\left( \frac{l}{\epsilon} \right) + \mathcal{O}(\epsilon^2).
$$
According to the Brown-Henneaux formula (1986), the central charge $c$ of the dual 2D CFT is related to the 3D Newton constant by:
$$
c = \frac{3 L}{2 G_N^{(3)}} \implies 4 G_N^{(3)} = \frac{6 L}{c}.
$$
Substituting this into the Ryu-Takayanagi formula:
$$
S(A) = \frac{\mathcal{L}_{\text{reg}}}{4 G_N^{(3)}} = \frac{2 L \ln(l / \epsilon)}{6 L / c} = \frac{c}{3} \ln\left( \frac{l}{\epsilon} \right).
$$
This matches the celebrated Calabrese-Cardy formula for the entanglement entropy of a CFT$_2$ interval.

---

### 3. Holographic Proof of Strong Subadditivity

The axiomatic foundation of quantum information theory requires that the von Neumann entropy satisfy the **Strong Subadditivity (SSA)** inequality for any three disjoint regions $A, B, C$:
$$
S(A \cup B \cup C) + S(B) \le S(A \cup B) + S(B \cup C).
$$
In general quantum mechanics, proving SSA (Lieb and Ruskai, 1973) is an exceptionally intricate mathematical theorem involving matrix analysis and operator trace inequalities. In holographic duality, Headrick and Takayanagi (2007) discovered that SSA reduces to an elementary geometric statement about cutting and recombining minimal surfaces.

Let $\gamma_{AB}$ and $\gamma_{BC}$ be the minimal surfaces homologous to $A \cup B$ and $B \cup C$. These two bulk surfaces intersect along some codimension-3 locus. Cutting $\gamma_{AB}$ and $\gamma_{BC}$ along their intersection and reconnecting the pieces produces two new smooth test surfaces:
- $\sigma_1$, homologous to $A \cup B \cup C$,
- $\sigma_2$, homologous to $B$.

By construction, the sum of their areas equals the sum of the original areas:
$$
\text{Area}(\sigma_1) + \text{Area}(\sigma_2) = \text{Area}(\gamma_{AB}) + \text{Area}(\gamma_{BC}).
$$
Because $\gamma_{ABC}$ is the *minimal* surface for $A \cup B \cup C$, $\text{Area}(\gamma_{ABC}) \le \text{Area}(\sigma_1)$. Similarly, because $\gamma_B$ is the *minimal* surface for $B$, $\text{Area}(\gamma_B) \le \text{Area}(\sigma_2)$. Summing these inequalities:
$$
\text{Area}(\gamma_{ABC}) + \text{Area}(\gamma_B) \le \text{Area}(\sigma_1) + \text{Area}(\sigma_2) = \text{Area}(\gamma_{AB}) + \text{Area}(\gamma_{BC}).
$$
Dividing by $4 G_N$ yields the exact Strong Subadditivity relation:
$$
S(A \cup B \cup C) + S(B) \le S(A \cup B) + S(B \cup C).
$$

---

### 4. Mathematical Invariants for Formal Verification

We specify four fundamental physical invariants for formal verification in `formal/RyuTakayanagiMinimalSurfaceInvariants.lean`:
1. **Entanglement Entropy Non-Negativity:** The holographic entanglement entropy $S(A) \ge 0$ is non-negative for all interval lengths $l \ge \epsilon$.
2. **Subadditivity Invariant:** For two adjacent disjoint intervals $A$ and $B$, $S(A \cup B) \le S(A) + S(B)$.
3. **Monotonicity with Subsystem Size:** Entanglement entropy grows monotonically with interval length $l$ ($l_1 > l_2 \implies S(l_1) \ge S(l_2)$).
4. **Central Charge Proportionality:** Entropy scales linearly with the central charge $c$.

---

### Lean 4 Certification Anchor
Only the following real-valued theorems in `formal/RyuTakayanagiMinimalSurfaceInvariants.lean` are machine-checked (0 `sorry`, axioms verified ⊆ `{propext, Classical.choice, Quot.sound}` via `scripts/check_lean_axioms.py`):
- `Weft.RyuTakayanagi.rt_entropy_nonneg`: Non-negativity of `S_RT(ℓ) = (c/3) log(ℓ/ε)` for `c ≥ 0` and `0 < ε ≤ ℓ`.
- `Weft.RyuTakayanagi.rt_entropy_mono`: Monotonicity of holographic entanglement entropy with subregion length `ℓ₁ ≤ ℓ₂`.
- `Weft.RyuTakayanagi.rt_strong_subadditivity_1d`: Strong subadditivity `S(a+b+d) + S(b) ≤ S(a+b) + S(b+d)` for positive 1D intervals.
