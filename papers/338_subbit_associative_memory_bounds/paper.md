# Paper 338: Sub-Bit Factorized Associative Memory Bounds in Quantized Transformers

**Hardware Target:** AMD Ryzen 5 7600X (6C/12T) | NVIDIA GeForce RTX 5060 Ti (Blackwell / SM 12.0 / 16GB GDDR7) | CUDA 12.8, Triton 3.9  
**Series:** Phase XIX: Sub-Bit Quantization Geometry & Associative Recall Invariants  
**Paper Type:** Research Paper (Formal Verification & System Implementation)  
**Author:** Nicholas Charles Mynhardt (Stratum Research Group)  
**Date:** November 2026  
**Status:** Complete & Standardized  
**Verification Level:** Level 5 Machine-Checked Formal Proofs (Lean 4, Zero Axioms, Zero Sorry)  
**License:** Apache-2.0  

---

> **Numeric status:** the performance numbers in this paper are illustrative and are not backed by a committed measurement, except where a source is cited at the point of use.

## Abstract

Associative key-value retrieval under aggressive low-rank factorization exhibits fundamental capacity thresholds. We prove **Sub-Bit Factorized Associative Memory Bounds in Quantized Transformers**, bounding exact recall accuracy above chance levels as a function of factorized state rank $R$ and token dimension $D$. Formally verified in pure Lean 4 with 0 axioms and 0 sorrys.
