# Stratum Monograph: Defensive Post-Quantum Migration Guide
## Transition Architectures for NIST FIPS 203, 204 & 205 Standards

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Security Classification:** Defensive Engineering Standard (Local Archive)  
**Date:** November 2026  

---

## 1. The Post-Quantum Transition Context
Current asymmetric cryptosystems relying on integer factorization (RSA) and discrete logarithms over finite fields or elliptic curves (ECDH, ECDSA, Ed25519) are susceptible to polynomial-time evaluation under Shor's algorithm on sufficiently scaled quantum processors. To preserve long-term confidentiality against passive interception ("Harvest Now, Decrypt Later"), systems must transition to quantum-resistant mathematical primitives.

The National Institute of Standards and Technology (NIST) has finalized the primary post-quantum standards:
- **FIPS 203:** Module-Lattice-Based Key-Encapsulation Mechanism (ML-KEM, based on CRYSTALS-Kyber).
- **FIPS 204:** Module-Lattice-Based Digital Signature Algorithm (ML-DSA, based on CRYSTALS-Dilithium).
- **FIPS 205:** Stateless Hash-Based Digital Signature Algorithm (SLH-DSA, based on SPHINCS+).

---

## 2. Hybrid Key Exchange Architectures (Dual-KEM)
During the transition era, defense-in-depth mandates the use of **hybrid key encapsulation mechanisms**. Combining a classical algorithm with a post-quantum algorithm ensures that security is maintained as long as *either* underlying problem remains intractable.

### 2.1 Combiner Formulation
Let $\text{KEM}_{\text{classical}}$ (e.g., X25519) and $\text{KEM}_{\text{PQ}}$ (e.g., ML-KEM-768) generate shared secrets $SS_{\text{classical}}$ and $SS_{\text{PQ}}$ respectively:

$$SS_{\text{hybrid}} = \text{HKDF-Extract}(\text{salt}, SS_{\text{classical}} \parallel SS_{\text{PQ}} \parallel \text{ContextInfo})$$

If an unexpected cryptanalytic breakthrough affects the lattice assumption of ML-KEM, classical 128-bit elliptic-curve security remains unbroken against classical adversaries. Conversely, if a quantum computer breaks X25519, ML-KEM prevents retrospective decryption.

---

## 3. Cryptographic Agility & Implementation Hardening
1. **Constant-Time Execution:** Lattice operations involving polynomial multiplication in polynomial quotient rings $\mathbb{Z}_q[X]/(X^n + 1)$ must be strictly constant-time to avoid timing and cache-collision side channels.
2. **Side-Channel Masking:** Implement higher-order masking for sensitive decoding and signing steps where physical device access is an adversary assumption.
3. **Decoupled Key Management:** Isolate cryptographic primitives behind standardized APIs (PKCS#11, Rust crypto traits) allowing seamless rotation of algorithm suites without application redesign.

---
*Stratum Research Group — Defensive Cryptographic Engineering*
