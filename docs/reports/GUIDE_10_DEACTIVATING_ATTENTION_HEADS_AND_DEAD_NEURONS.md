# Deep Technical Guide 10: Surgical Deactivation of Defective Attention Heads & Dead Neurons

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Defect Profiles
Large language models invariably contain defective sub-components that consume memory and compute while degrading performance:
1. **Dead Neurons in FFNs:** Neurons whose intermediate activations evaluate to $\le 0$ across all prompts under standard SwiGLU / GeLU activations. In a 70B model, up to $12\%$ of intermediate neurons are completely dead.
2. **Defective / Jailbreak Attention Heads:** Heads that exhibit degenerate attention patterns (e.g. attending $100\%$ of attention weight to commas or newline tokens) or act as vulnerable bypass channels for adversarial prefix injections.

WEFT incorporates automated diagnostic tools (`scripts/model_diagnostics.py`) and surgery scripts (`scripts/model_circuit_editor.py`) to deactivate these defective structures without modifying tensor shapes or breaking downstream SIMD execution pipelines.

```
+---------------------------------------------------------------------------------------------------+
|                           ATTENTION HEAD SURGICAL ZEROING MECHANICS                               |
+---------------------------------------------------------------------------------------------------+
|  Attention Block Output Projection Matrix W_O in R^{D x (H * d_h)}                                |
|  Where: H = Number of Attention Heads, d_h = Head Dimension                                       |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              DEFECTIVE HEAD IDENTIFICATION                      |
                 |  Target Head Index: h_defect in [0, H-1]                        |
                 |  Column Slice in W_O: [h_defect * d_h : (h_defect + 1) * d_h]   |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              SURGICAL ZEROING (ABLATION)                        |
                 |  W_O[:, h_defect * d_h : (h_defect + 1) * d_h] = 0.0            |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |  Outcome: Head h_defect contributes zero to residual stream.    |
                 |  Tensor dimensions remain identical. SIMD kernels run unchanged.|
                 +-----------------------------------------------------------------+
```

---

## 1. Dead Neuron Pruning in SwiGLU Feed-Forward Networks

In modern Llama-3 / Gemma-4 FFN architectures, each layer computes:
$$\text{FFN}(x) = \left( \text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}}) \right) W_{\text{down}}$$
where $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{D \times D_{\text{inter}}}$ and $W_{\text{down}} \in \mathbb{R}^{D_{\text{inter}} \times D}$.

If intermediate neuron $j \in [0, D_{\text{inter}}-1]$ is dead:
1. Column $j$ of $W_{\text{gate}}$ and $W_{\text{up}}$ can be permanently zeroed.
2. Row $j$ of $W_{\text{down}}$ evaluates to:
   $$W_{\text{down}}[j, :] = \mathbf{0}$$

### Hardware Optimization:
In sub-bit quantized shards, zeroed rows compress into sparse all-zero bitplanes ($B_0 = 0, B_1 = 0$), completely skipping memory bus traffic during inference!

---

## 2. Production Python Script for Attention Head Ablation

```python
import numpy as np

def ablate_attention_head(
    w_out: np.ndarray, 
    head_idx: int, 
    num_heads: int, 
    head_dim: int
) -> np.ndarray:
    col_start = head_idx * head_dim
    col_end = (head_idx + 1) * head_dim
    
    w_edited = w_out.copy()
    if w_edited.shape[1] == num_heads * head_dim:
        w_edited[:, col_start:col_end] = 0.0
    elif w_edited.shape[0] == num_heads * head_dim:
        w_edited[col_start:col_end, :] = 0.0
    else:
        raise ValueError("Matrix dimensions do not match num_heads * head_dim.")
        
    print(f"[SUCCESS] Ablated Attention Head {head_idx} (Columns {col_start} to {col_end})")
    return w_edited
```
