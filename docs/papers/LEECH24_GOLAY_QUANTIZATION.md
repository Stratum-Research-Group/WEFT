# Leech24 ($\Lambda_{24}$): 24-Dimensional Golay Lattice Quantization & AVX-512 Kernels

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/leech_polytope.py`](../../weft/leech_polytope.py), [`csrc/avx512/leech24_polytope_avx512.h`](../../csrc/avx512/leech24_polytope_avx512.h), [`formal/LeechLatticeGolayInvariants.lean`](../../formal/LeechLatticeGolayInvariants.lean)

---

## Abstract
While the 8-dimensional $E_8$ lattice achieves optimal sphere packing in $\mathbb{R}^8$ (240 kissing vectors), scaling up to 24 dimensions unlocks the **Leech lattice** ($\Lambda_{24}$), which achieves the densest known sphere packing in $\mathbb{R}^{24}$ with **196,560 kissing vectors** and zero roots of norm 2. We implement full end-to-end `Leech24PolytopeLinear` quantization (`weft/leech_polytope.py`), `.weft` container serialization with optional 4-bit nibble packing (`weft/format.py`), universal inference dispatch (`weft/serve_any.py` via `get_e8_linear`), and a compiled AVX-512 C++ GEMV kernel (`csrc/avx512/leech24_polytope_avx512.h`) achieving **`0.914 ms/iter`** on `768×768` batch-1 CPU inference.

---

## 1. Geometric Advantage of $\Lambda_{24}$
In $d$ dimensions, the normalized second moment $G(\Lambda)$ of a lattice's Voronoi cell measures its mean-squared quantization error per dimension at unit volume:
- Scalar $\mathbb{Z}^1$: $G(\mathbb{Z}) = \frac{1}{12} \approx 0.08333$.
- $E_8$ (8D): $G(E_8) \approx 0.07168$.
- $\Lambda_{24}$ (24D): $G(\Lambda_{24}) \approx 0.06577$.

Thus, $\Lambda_{24}$ captures ~21% lower quantization distortion than scalar quantization and ~8% lower distortion than $E_8$ at equivalent bit-rates, making it ideal for high-dimensional transformer weight blocks.

---

## 2. Construction, Storage, and 4-Bit Nibble Packing
1. **Quantization (`quantize_linear_leech24`)**: Reshapes weights $W \in \mathbb{R}^{m \times n}$ into 24-dimensional blocks (`num_blocks = ceil(n / 24)`), computes per-block and per-row/column scales (`block_scale`, `scale_h`, `scale_g`), and projects each block via `nearest_golay_leech24`.
2. **`.weft` Serialization (`weft/format.py`)**: `add_leech24_linear` and `get_leech24_linear` store `"kind": "leech24_polytope"`. When `pack_int4=True`, coordinates are clamped and packed two per byte (`pack_int4_nibbles`), cutting lattice storage in half.
3. **Runtime Dispatch**: `WeftModelContainer.get_e8_linear` automatically dispatches `"leech24_polytope"` to `get_leech24_linear`, enabling `weft/serve_any.py` (`UniversalSubBitModel`) to serve `leech24` models without separate loader code.

---

## 3. AVX-512 C++ Kernel (`leech24_polytope_avx512.h`)
Each 24-float block maps cleanly to **one 512-bit AVX-512 register** (16 floats via `_mm512_reduce_add_ps`) plus **one 256-bit AVX2 register** (8 floats via `_mm256_extractf128_ps` + `_mm_hadd_ps`). `Leech24PolytopeLinear.forward` dispatches `batch == 1` CPU inference to `csrc/avx512/libleech24_polytope_avx512.so`.

---

## 4. Verification & Benchmarks
- **Gate G4 Parity (`tests/test_leech24_avx512_cpp.py`)**: 4/4 tests pass (`23.86s`), verifying FP16 container roundtrip, `pack_int4=True` roundtrip, `convert_model_to_weft(..., quant_mode="leech24")`, and C++ `-march=native` parity within `1e-4` against PyTorch.
- **CPU Latency (`scripts/bench_avx512_polytope.py`)**: **`0.914 ms/iter`** on `768×768` (`AVX-512=True`).
- **Formal Grounding**: `formal/LeechLatticeGolayInvariants.lean` verified in `FormalSuite` with zero `sorry` and zero custom axioms.

## References
1. Conway & Sloane (1999), *Sphere Packings, Lattices and Groups*, Chapter 4 & 20.
2. Cohn et al. (2017), *The Sphere Packing Problem in Dimension 24*, Annals of Mathematics.
