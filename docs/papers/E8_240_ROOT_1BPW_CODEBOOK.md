# Sub-2-BPW E8 Codebook Quantization: 240 Minimal Roots, Superblock Scales, and True-Residual Multi-Shell LDLQ

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/e8_polytope.py`](../../weft/e8_polytope.py), [`weft/format.py`](../../weft/format.py), [`weft/converter.py`](../../weft/converter.py), [`tests/test_e8_ldlq_quality.py`](../../tests/test_e8_ldlq_quality.py)

---

## Abstract
While packed 4-bit nibble $E_8$ quantization (`pack_int4=True`) stores lattice coordinates at $4.0\text{ BPW}$, per-8-element `float16` block scales add $2.0\text{ BPW}$ per shell, pushing 2-shell containers to $12.0\text{ BPW}$—only $25\%$ below raw FP16. We introduce **240-root $E_8$ codebook quantization** (`E8Codebook1BPWLinear`, `quant_mode="e8_1bpw"` and `"e8_1bpw_ldlq"`), which indexes the $240$ minimal roots of $E_8$ (plus $16$ zero/axis entries) into a single `uint8` per 8D block ($1.0\text{ BPW}$) paired with `uint8` micro-scales and 8-block `float16` super-scales ($1.0 + 0.25\text{ BPW}$). We further resolve residual collapse in 2-shell LDLQ by fitting secondary shells against the unquantized rotated weight residual $W_{\text{rot,orig}} - \hat{W}_0$ rather than the already-compensated LDLQ buffer.

---

## 1. The 240 Minimal Root Codebook ($1.0\text{ BPW}$)
The $E_8$ root system $\Phi(E_8) \subset \mathbb{R}^8$ has exactly $240$ minimal vectors of squared Euclidean norm $\|r\|_2^2 = 2$:
1. **$112$ integer-type roots:** $\binom{8}{2} \times 4 = 112$ vectors of the form $(\pm 1, \pm 1, 0, 0, 0, 0, 0, 0)$.
2. **$128$ half-integer spinor roots:** $2^7 = 128$ vectors of the form $(\pm \tfrac{1}{2})^8$ with an even number of minus signs.

Padding with $0 \in \mathbb{R}^8$ and $15$ axis-aligned unit vectors yields a $256$-entry `float16` lookup table (`build_e8_240_codebook`). Each 8-weight block is assigned its maximum-cosine-similarity entry $i^* = \arg\max_i \langle w_{\text{blk}}, \hat{c}_i \rangle$ followed by exact least-squares projection:
$$s_{\text{blk}} = \max\!\left(\frac{\langle w_{\text{blk}}, c_{i^*} \rangle}{\|c_{i^*}\|_2^2},\, 10^{-6}\right).$$

---

## 2. Hierarchical `uint8` Superblock Scale Compression
Storing one `float16` scale per 8 weights costs $16 / 8 = 2.0\text{ BPW}$. `quantize_block_scales_u8` groups $g = 8$ consecutive 8D blocks ($64$ weights) under one `float16` super-scale $S_G = \max_{b \in G} s_b$ and quantizes each block's relative scale to `uint8`:
$$q_b = \text{clip}\!\left(\left\lfloor \frac{s_b}{S_G} \cdot 255 \right\rceil, 0, 255\right) \in \{0,\dots,255\}.$$
This reduces scale overhead from $2.0\text{ BPW}$ to $1.0 + \frac{16}{64} = 1.25\text{ BPW}$ per shell, and is supported uniformly across `E8Codebook1BPWLinear`, `E8PolytopeLinear`, and `Leech24PolytopeLinear` via `u8_scales=True`.

---

## 3. True-Residual Multi-Shell `e8_1bpw_ldlq`
In `quantize_linear_e8_1bpw_ldlq`, 64×64 Cholesky LDLQ error-feedback modifies remaining columns of $W_{\text{rot}}$ during shell-0 quantization. If shell 1 were fit on the mutated `w_rot`, the residual $W_{\text{rot}} - \hat{W}_0$ would vanish over the already-quantized blocks. Preserving $W_{\text{rot,orig}}$ prior to the LDLQ loop and fitting shell $s \ge 1$ on $W_{\text{rot,orig}} - \sum_{k < s} \hat{W}_k$ recovers coherent multi-shell refinement.

---

## 4. Observed Measurements
- **`DeepSeek-R1-Distill-Qwen-1.5B` (`e8_1bpw`, `compress_entropy=True`, `quantize_lm_head=False`)**: Converted in `94.42s` to **`1215.67 MB`** on disk (~`325 MB` transformer body + `890 MB` FP16 embeddings/`lm_head`) and **`1.223 GiB`** GPU VRAM.
- **`gpt2` (`e8_1bpw_ldlq`, `num_shells=2`, `quantize_embeddings_int4=True`, `compress_entropy=True`)**: Converted in `95.57s` to **`191.79 MB`** on disk and **`0.12 GiB`** GPU VRAM, producing coherent text after the true-residual fix (`test_e8_ldlq_quality.py`: `15 passed`).
