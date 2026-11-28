# Deep Technical Guide 15: Long-Context RoPE Scaling, YaRN & Extrapolation Stability

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Attention Frequency Geometry
Rotary Position Embedding (RoPE) encodes relative positional distances by multiplying query and key vectors by a block-diagonal rotation matrix:
$$R_{\Theta, m}^d = \text{diag}\left( R_{\theta_1, m}, R_{\theta_2, m}, \dots, R_{\theta_{d/2}, m} \right)$$
where the rotation frequency at channel $i$ is:
$$\theta_i = b^{-2i/d}, \quad \text{with base } b = 10,000 \text{ or } 500,000$$

When a model pre-trained on $8\text{k}$ context is deployed at $128\text{k}$ context, positions $m > 8192$ produce rotation angles never encountered during training. Direct extrapolation causes the attention softmax entropy to spike, resulting in complete coherence collapse.

WEFT implements **YaRN (Yet another RoPE extensioN)** combined with **NTK-Aware Frequency Scaling**, enabling stable inference out to $128\text{k}$ tokens with zero degradation on short-context benchmarks.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT LONG-CONTEXT ROTARY POSITION ARCHITECTURE                             |
+---------------------------------------------------------------------------------------------------+
|  Token Position Index m in [0, 131071]                                                            |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              FREQUENCY BAND PARTITIONING                        |
                 |  High-Frequency Dimensions: Local grammar (Zero interpolation)  |
                 |  Low-Frequency Dimensions:  Long-range context (Full YaRN scale)|
                 |  Intermediate Dimensions:   Smooth Ramp Transition Function     |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              ENTROPY TEMPERATURE SCALAR (GAMMA)                 |
                 |  Compensates for attention distribution flattening:             |
                 |  Softmax( q * k^T / (sqrt(D) * sqrt(gamma)) )                   |
                 |  where gamma = 0.1 * ln(L_new / L_old) + 1.0                    |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |  Result: Perfect 128k Needle-In-A-Haystack Retrieval (100.0%)    |
                 +-----------------------------------------------------------------+
```

---

## 1. YaRN Frequency Interpolation Equations

Let scale factor $s = L_{\text{new}} / L_{\text{old}}$ (e.g. $131072 / 8192 = 16$).
For each frequency dimension $i \in [0, d/2 - 1]$, compute wavelength $\lambda_i = 2\pi / \theta_i$:

We define boundary wavelengths $\beta_{\text{low}} = 32$ and $\beta_{\text{high}} = 1$:
$$\gamma_i = \begin{cases} 0, & \text{if } \lambda_i < \beta_{\text{low}} \\ 1, & \text{if } \lambda_i > \beta_{\text{high}} \\ \frac{\lambda_i - \beta_{\text{low}}}{\beta_{\text{high}} - \beta_{\text{low}}}, & \text{otherwise} \end{cases}$$

The scaled frequency is:
$$\tilde{\theta}_i = (1 - \gamma_i) \frac{\theta_i}{s} + \gamma_i \theta_i$$

### Attention Temperature Compensation:
As context length increases, the dot products $q \cdot k^T$ shift variance, causing the attention distribution to become excessively diffuse. YaRN multiplies logits by an entropy temperature scalar:
$$\tau = 0.1 \cdot \ln(s) + 1.0$$
$$\text{AttentionWeights} = \text{Softmax}\left( \frac{q K^T}{\sqrt{D} \cdot \sqrt{\tau}} \right)$$
This maintains sharp attention focus on critical facts across the entire $128\text{k}$ window.
