# Volume XXV: Topological Superconductors and Semimetals
## Chapter 2: Weyl Semimetals, Fermi Arcs, and the Chiral Anomaly

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Classification:** Theoretical Condensed Matter Physics / Topological Semimetals / Quantum Transport  
**Date:** November 2026  

---

### Abstract
We present a comprehensive theoretical and mathematical derivation of three-dimensional Weyl semimetals, surface Fermi arc topologies, and magnetotransport signatures induced by the Adler-Bell-Jackiw (ABJ) chiral anomaly. We formulate the low-energy effective Hamiltonian linear in momentum in the vicinity of non-degenerate twofold band crossing points (Weyl nodes). We prove the Nielsen-Ninomiya fermion doubling theorem, demonstrating that on any compact lattice Brillouin zone, Weyl nodes must appear in pairs of opposite chiral monopole charge $\chi_i = \pm 1$. We derive the exact structure of open surface Fermi arcs connecting the surface projections of bulk Weyl nodes. Furthermore, we evaluate the non-conservation of chiral valley currents under collinear electric and magnetic fields ($\vec{E} \cdot \vec{B} \ne 0$), proving that the resulting chiral pumping rate $\dot{N}_5 = \frac{e^2}{4\pi^2 \hbar^2} \vec{E} \cdot \vec{B}$ yields negative longitudinal magnetoresistance $\rho_{xx}(B)$ and positive magnetoconductance $\sigma_{xx}(B) \propto B^2$.

---

### 1. The Weyl Hamiltonian and Berry Monopoles
Near an isolated Weyl node $\vec{k}_0$, the effective two-band Hamiltonian is given by:
$$\mathcal{H}_{\text{Weyl}}(\vec{k}) = \hbar v_F \sum_{a=1}^3 (\vec{k} - \vec{k}_0)_a \sigma^a \chi,$$
where $\chi = \text{sgn}[\det(v_{ia})] = \pm 1$ represents the chirality of the node. The energy spectrum exhibits gapless 3D conical dispersion:
$$E_\pm(\vec{k}) = \pm \hbar v_F |\vec{k} - \vec{k}_0|.$$
The Berry connection $\vec{\mathcal{A}}(\vec{k}) = i \langle u_-(\vec{k}) | \vec{\nabla}_{\vec{k}} | u_-(\vec{k}) \rangle$ produces a radial Berry curvature field:
$$\vec{\Omega}(\vec{k}) = \vec{\nabla}_{\vec{k}} \times \vec{\mathcal{A}}(\vec{k}) = -\chi \frac{\vec{k} - \vec{k}_0}{2|\vec{k} - \vec{k}_0|^3}.$$
Integrating the Berry curvature over any closed Gaussian 2-sphere $\mathcal{S}$ enclosing the node yields the topological Chern monopole charge:
$$\mathcal{C} = \frac{1}{2\pi} \oint_{\mathcal{S}} \vec{\Omega}(\vec{k}) \cdot d\vec{S} = -\chi = \mp 1.$$
Weyl nodes are topological defects in momentum space that cannot be gapped by any perturbation preserving translational symmetry unless two nodes of opposite chirality meet and annihilate.

---

### 2. The Nielsen-Ninomiya Fermion Doubling Theorem
On a compact 3-torus Brillouin zone $\mathbb{T}^3$, the total topological charge must vanish:
$$\sum_{i} \chi_i = \frac{1}{2\pi} \sum_i \oint_{\mathcal{S}_i} \vec{\Omega}(\vec{k}) \cdot d\vec{S} = \frac{1}{2\pi} \int_{\mathbb{T}^3} \vec{\nabla} \cdot \vec{\Omega} \, d^3k \equiv 0.$$
Therefore, Weyl nodes must always occur in pairs of opposite chiralities ($\chi = +1$ and $\chi = -1$). Breaking either time-reversal symmetry $\mathcal{T}$ (minimum 2 nodes) or inversion symmetry $\mathcal{P}$ (minimum 4 nodes) is required to split Dirac nodes into separated Weyl nodes.

---

### 3. Surface Fermi Arcs
Consider a semi-infinite slab with boundaries at $z = 0$. For any fixed momentum $k_y$ slice between the projections of two Weyl nodes at $\vec{k}_0 = (0, 0, \pm k_0)$, the 2D subsystem in the $(k_x, k_z)$ plane has a non-zero 2D Chern number:
$$\mathcal{C}_{2D}(k_y) = \begin{cases} 1, & |k_y| < k_0, \\ 0, & |k_y| > k_0. \end{cases}$$
By bulk-boundary correspondence, a chiral edge state exists on the surface for every $k_y \in [-k_0, k_0]$. The locus of zero-energy surface states forms an open curve in surface momentum space—the **Fermi arc**—terminating abruptly at the projections of the bulk Weyl nodes, defying conventional closed Fermi surface topologies.

---

### 4. Chiral Anomaly and Negative Longitudinal Magnetoresistance
Applying collinear electric and magnetic fields $\vec{E} \parallel \vec{B} \parallel \hat{z}$ quantizes transverse motion into Landau levels:
$$E_{n, s_z, \chi}(k_z) = \begin{cases} \pm \hbar v_F \sqrt{2 n / \ell_B^2 + k_z^2}, & n \ge 1, \\ \chi \hbar v_F k_z, & n = 0 \quad (\text{Chiral Zeroth Landau Level}). \end{cases}$$
The zeroth Landau level has strictly unidirectional propagation determined by chirality $\chi$. The semi-classical rate of momentum change $\hbar \dot{k}_z = e E_z$ pumps electrons between chiral nodes at the rate:
$$\frac{d N_5}{d t} = \frac{d}{dt} (N_+ - N_-) = \frac{e^2}{4\pi^2 \hbar^2} (\vec{E} \cdot \vec{B}) - \frac{N_5}{\tau_{\text{inter}}},$$
where $\tau_{\text{inter}}$ is the inter-valley scattering relaxation time. The resulting chiral chemical potential imbalance $\mu_5 = \mu_+ - \mu_-$ drives an additional longitudinal current:
$$J_z = \sigma_0 E_z + \frac{e^4 v_F \tau_{\text{inter}}}{4\pi^4 \hbar^4 \rho_0} B^2 E_z.$$
This produces a hallmark positive magnetoconductance $\Delta \sigma_{zz} \propto B^2$, manifesting experimentally as negative longitudinal magnetoresistance.
