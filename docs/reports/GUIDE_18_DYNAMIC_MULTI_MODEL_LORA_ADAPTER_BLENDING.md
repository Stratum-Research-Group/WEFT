# Deep Technical Guide 18: Dynamic Multi-Model LoRA Adapter Blending in Latent Space

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Adapter Geometry
Low-Rank Adaptation (LoRA) decomposes weight updates into two low-rank matrices:
$$\Delta W = B \cdot A, \quad \text{where } B \in \mathbb{R}^{D_{\text{out}} \times R}, \; A \in \mathbb{R}^{R \times D_{\text{in}}}, \; R \ll \min(D_{\text{in}}, D_{\text{out}})$$

In multi-task environments, tasks require combining distinct specialized skills (e.g., $70\%$ Code Optimization $+ 30\%$ Mathematical Proof Formulation). Traditional runtimes require merging weights offline and reloading new checkpoints.

WEFT implements **Dynamic Latent Adapter Blending** (`csrc/cli/weft_adapter.h`):
- Multiple LoRA adapters reside simultaneously in shared memory.
- At runtime, forward passes evaluate adapter projections dynamically:
  $$y = W_0 x + \sum_{k=1}^K \alpha_k \cdot (B_k A_k x)$$
  where $\alpha_k$ is the dynamically assigned adapter mixture coefficient.
- **Zero Disk Writes:** Adapters blend on-the-fly in L2 cache without touching the underlying 1.58 BPW frozen base weights.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT DYNAMIC ADAPTER BLENDING ARCHITECTURE                                 |
+---------------------------------------------------------------------------------------------------+
|  Input Hidden Activation: x in R^{D_in}                                                           |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                         +------------------------+------------------------+
                         |                                                 |
                         v                                                 v
        +----------------------------------+              +----------------------------------+
        |  Frozen 1.58 BPW Base Projection |              |  LoRA Adapter 1: Math Specialist |
        |  y_base = W_0 * x (AVX-512 GEMV) |              |  Delta_y1 = B_1 * (A_1 * x)      |
        +----------------+-----------------+              +----------------+-----------------+
                         |                                                 |
                         |                        +------------------------+
                         |                        |
                         |                        v
                         |        +----------------------------------+
                         |        |  LoRA Adapter 2: Code Specialist |
                         |        |  Delta_y2 = B_2 * (A_2 * x)      |
                         |        +----------------+-----------------+
                         |                         |
                         v                         v
        +------------------------------------------------------------------+
        |  Dynamic Blending Accumulator:                                   |
        |  y_final = y_base + alpha_1 * Delta_y1 + alpha_2 * Delta_y2      |
        +------------------------------------------------------------------+
```

---

## 1. High-Performance AVX-512 Adapter Kernel

From `csrc/cli/weft_adapter.h`:

```cpp
#include <immintrin.h>
#include <vector>
#include <cstdint>

struct LoraAdapter {
    const float* A_matrix; // [Rank, D_in]
    const float* B_matrix; // [D_out, Rank]
    int rank;
    float scaling; // alpha / rank
};

void blend_adapters_forward(
    const float* input_x,         // [D_in]
    float* inout_y,               // [D_out] (already contains W_0 * x)
    const std::vector<LoraAdapter>& adapters,
    const std::vector<float>& mixture_weights,
    int d_in,
    int d_out
) {
    alignas(64) float r_buffer[64]; // Temporary rank buffer (Rank <= 64)

    for (size_t k = 0; k < adapters.size(); ++k) {
        float mix = mixture_weights[k] * adapters[k].scaling;
        if (std::abs(mix) < 1e-6f) continue;

        int rank = adapters[k].rank;
        const float* A = adapters[k].A_matrix;
        const float* B = adapters[k].B_matrix;

        // Step 1: r = A * x (Dimension: [Rank])
        for (int r = 0; r < rank; ++r) {
            __m512 v_sum = _mm512_setzero_ps();
            for (int d = 0; d < d_in; d += 16) {
                __m512 va = _mm512_loadu_ps(A + r * d_in + d);
                __m512 vx = _mm512_loadu_ps(input_x + d);
                v_sum = _mm512_fmadd_ps(va, vx, v_sum);
            }
            r_buffer[r] = _mm512_reduce_add_ps(v_sum);
        }

        // Step 2: y += mix * (B * r) (Dimension: [D_out])
        __m512 v_mix = _mm512_set1_ps(mix);
        for (int d = 0; d < d_out; d += 16) {
            __m512 vy = _mm512_loadu_ps(inout_y + d);
            for (int r = 0; r < rank; ++r) {
                __m512 vb = _mm512_loadu_ps(B + r * d_out + d);
                __m512 vr = _mm512_set1_ps(r_buffer[r]);
                vy = _mm512_fmadd_ps(_mm512_mul_ps(vb, vr), v_mix, vy);
            }
            _mm512_storeu_ps(inout_y + d, vy);
        }
    }
}
```
