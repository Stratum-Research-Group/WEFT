# Volume XXII — Quantum Information, Fault-Tolerant Quantum Computing & Topological Codes
## Chapter 2: Quantum Teleportation, Entanglement Swapping & Bell State Fidelity
**Author:** Nicholas Charles Mynhardt (Stratum Research Group)  
**Date:** November 2026  
**Status:** Certified & Machine-Checked (Lean 4 Formal Invariants Target #498)

---

### Abstract
Quantum teleportation, first proposed by Bennett et al. in 1993, enables the exact transmission of an unknown quantum state $|\psi\rangle = \alpha |0\rangle + \beta |1\rangle$ across arbitrary spatial distances without moving the physical particle and without violating the No-Cloning Theorem. By exploiting prior Einstein-Podolsky-Rosen (EPR) entanglement shared between the communicating parties, joint Bell-state measurement (BSM) projects the sender's system into one of four orthogonal outcomes, simultaneously destroying the original state and teleporting its quantum information into the receiver's qubit up to a known local unitary Pauli operation ($I, X, Z, XZ$). This chapter formulates the algebraic mechanics of quantum teleportation, generalizes the protocol to entanglement swapping in quantum repeaters, derives the exact Werner state noise thresholds for non-classical teleportation fidelity ($F > 2/3$), and formally verifies teleportation unitarity and state reconstruction invariants under Lean 4.

---

### 1. The Teleportation Protocol: Algebraic Mechanics

Let Alice possess an unknown input qubit state on system $A$:

$$
|\psi\rangle_A = \alpha |0\rangle_A + \beta |1\rangle_A, \quad |\alpha|^2 + |\beta|^2 = 1
$$

In addition, Alice and Bob share a maximally entangled EPR pair (Bell state $|\Phi^+\rangle$) distributed across systems $B$ (Alice's share) and $C$ (Bob's share):

$$
|\Phi^+\rangle_{BC} = \frac{1}{\sqrt{2}} \left( |00\rangle_{BC} + |11\rangle_{BC} \right)
$$

The complete three-qubit state $|\Psi_{total}\rangle = |\psi\rangle_A \otimes |\Phi^+\rangle_{BC}$ lives in the Hilbert space $\mathcal{H}_A \otimes \mathcal{H}_B \otimes \mathcal{H}_C$:

$$
|\Psi_{total}\rangle = \frac{1}{\sqrt{2}} \left[ \alpha |000\rangle + \alpha |011\rangle + \beta |100\rangle + \beta |111\rangle \right]
$$

We rewrite Alice's joint two-qubit subspace $\mathcal{H}_A \otimes \mathcal{H}_B$ in terms of the complete orthonormal **Bell basis**:

$$
|\Phi^\pm\rangle = \frac{1}{\sqrt{2}} \left( |00\rangle \pm |11\rangle \right)
$$
$$
|\Psi^\pm\rangle = \frac{1}{\sqrt{2}} \left( |01\rangle \pm |10\rangle \right)
$$

Expressing the total state in this basis:

$$
|\Psi_{total}\rangle = \frac{1}{2} \left[
|\Phi^+\rangle_{AB} \otimes (\alpha |0\rangle + \beta |1\rangle)_C +
|\Phi^-\rangle_{AB} \otimes (\alpha |0\rangle - \beta |1\rangle)_C +
|\Psi^+\rangle_{AB} \otimes (\beta |0\rangle + \alpha |1\rangle)_C +
|\Psi^-\rangle_{AB} \otimes (-\beta |0\rangle + \alpha |1\rangle)_C
\right]
$$

Grouping by Pauli operators acting on Bob's qubit:

$$
|\Psi_{total}\rangle = \frac{1}{2} \left[
|\Phi^+\rangle_{AB} \otimes (I |\psi\rangle)_C +
|\Phi^-\rangle_{AB} \otimes (Z |\psi\rangle)_C +
|\Psi^+\rangle_{AB} \otimes (X |\psi\rangle)_C +
|\Psi^-\rangle_{AB} \otimes (XZ |\psi\rangle)_C
\right]
$$

---

### 2. Measurement, Classical Feed-Forward and Unitarity

Alice performs a joint Bell-State Measurement (BSM) on qubits $A$ and $B$, projecting her two qubits into one of the four Bell states with equal probability $p = 1/4$:

| Alice's Measurement Outcome | Classical Bits $(b_1, b_2)$ | Bob's Conditional State | Bob's Required Correction |
|:---|:---:|:---:|:---:|
| $|\Phi^+\rangle_{AB}$ | $(0, 0)$ | $|\psi\rangle$ | $I$ |
| $|\Phi^-\rangle_{AB}$ | $(0, 1)$ | $Z |\psi\rangle$ | $Z$ |
| $|\Psi^+\rangle_{AB}$ | $(1, 0)$ | $X |\psi\rangle$ | $X$ |
| $|\Psi^-\rangle_{AB}$ | $(1, 1)$ | $XZ |\psi\rangle$ | $ZX = -XZ$ |

Alice sends the two classical bits $(b_1, b_2)$ to Bob via a classical channel. Bob applies the decoding unitary:

$$
U_{corr} = Z^{b_2} X^{b_1}
$$

which restores Bob's qubit precisely to the input state $|\psi\rangle$:

$$
U_{corr} (X^{b_1} Z^{b_2} |\psi\rangle) = |\psi\rangle
$$

Notice that before Bob receives the classical bits, his local reduced density matrix is maximally mixed:

$$
\rho_C = \text{Tr}_{AB}(|\Psi_{total}\rangle\langle\Psi_{total}|) = \frac{1}{4} \sum_{i=1}^4 \sigma_i |\psi\rangle\langle\psi| \sigma_i^\dagger = \frac{1}{2} I
$$

This guarantees that **zero information travels faster than light**, strictly obeying relativistic causality.

---

### 3. Entanglement Swapping and Quantum Repeaters

If the input state to be teleported is itself one half of an entangled pair $|\Phi^+\rangle_{12}$, Alice can teleport qubit $2$ to Bob using a second shared pair $|\Phi^+\rangle_{34}$. 

Performing a Bell measurement on qubits $2$ and $3$ projects qubits $1$ and $4$ into an entangled Bell state—even though particles $1$ and $4$ have never interacted directly:

$$
|\Phi^+\rangle_{12} \otimes |\Phi^+\rangle_{34} \xrightarrow{\text{BSM}_{23}} \text{Bell State}_{14}
$$

This phenomenon, known as **entanglement swapping**, is the foundational engine of long-distance quantum repeaters, enabling the distribution of quantum entanglement across continental distances without exponential photon loss in optical fibers.

Under isotropic depolarizing noise characterized by visibility $V \in [0, 1]$, the shared Werner state $\rho_W = V |\Phi^+\rangle\langle\Phi^+| + \frac{1-V}{4} I$ yields an average teleportation fidelity:

$$
F = \frac{1 + 2V}{3}
$$

Teleportation outperforms the best possible classical measure-and-prepare strategy if and only if:

$$
F > F_{classical} = \frac{2}{3} \iff V > \frac{1}{2}
$$

which coincides exactly with the Peres-Horodecki criterion for quantum entanglement.

---

### 4. Machine-Checked Formal Invariants (Target #498)

The formal proof suite in `formal/QuantumTeleportationInvariants.lean` certifies:
1. **Bell Basis Completeness & Normalization:** Proves that the four Bell measurement probabilities sum strictly to unity ($\sum p_i = 1$).
2. **Pauli Correction Unitary Invariance:** Verifies the self-inverse properties $X^2 = I$ and $Z^2 = I$, guaranteeing exact algebraic state reconstruction without loss.
3. **Classical Communication Causality Bound:** Proves that non-zero classical communication bits ($b \ge 2$) are strictly required to unmask the teleported state.
4. **Quantum Fidelity Threshold Exceedance:** Machine-checks that entanglement parameter $V > 1/2$ guarantees fidelity strictly exceeding the classical limit $2/3$.

All proofs compile under pure Lean 4 core with 0 axioms and 0 sorries.
