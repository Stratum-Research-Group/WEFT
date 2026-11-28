# Deep Technical Guide 08: Orthogonal Subspace Projection for Activation Surgery

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Mathematical Rigor
Mechanistic interpretability shows that high-level concepts (such as refusal, sycophancy, deception, and bias) are represented as **linear directions in activation space**. For example, the decision to refuse a user prompt corresponds to the activation vector $h_l$ aligning with a specific refusal direction $v_{\text{refusal}} \in \mathbb{R}^D$:
$$\text{Score}_{\text{refusal}} = \langle h_l, v_{\text{refusal}} \rangle$$

Traditional safety alignment uses reinforcement learning from human feedback (RLHF), which is compute-intensive and prone to superficial alignment ("jailbreaks").

**Orthogonal Subspace Projection** surgically alters the model's physical weights ($W$) so that the model mathematically **cannot express activations along direction $v$**, eliminating targeted behaviors at zero retraining cost.

```
+---------------------------------------------------------------------------------------------------+
|                         ORTHOGONAL SUBSPACE PROJECTION OPERATOR                                   |
+---------------------------------------------------------------------------------------------------+
|  Target Latent Behavioral Direction: v in R^D (e.g. Sycophancy / Bias Vector)                     |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              SUBSPACE PROJECTION MATRIX CONSTRUCTION            |
                 |  P_v = (v * v^T) / (v^T * v)  (Rank-1 Projection Matrix)         |
                 |  P_null = I_D - P_v           (Nullspace Orthogonal Complement)  |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              WEIGHT MATRIX DOWN-PROJECTION UPDATE               |
                 |  W_down_new = W_down * P_null                                   |
                 |  Verification: For any input x, W_down_new * v = 0 identically  |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |  Outcome: Target behavior eliminated with zero capability loss   |
                 +-----------------------------------------------------------------+
```

---

## 1. Mathematical Derivation

Let $W \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$ be a linear layer projection matrix (such as the down-projection layer in an FFN or the output projection $W_O$ in an attention block).

1. Given a normalized target direction $v \in \mathbb{R}^{D_{\text{in}}}$ where $\|v\|_2 = 1$:
   The parallel component of any input vector $x$ along $v$ is:
   $$x_\parallel = (v^T x) v = (v v^T) x$$
   The orthogonal component in the nullspace is:
   $$x_\perp = x - x_\parallel = (I - v v^T) x$$

2. We define the orthogonal nullspace operator:
   $$P_\perp = I - v v^T$$

3. Updating the weight matrix:
   $$W' = W P_\perp = W (I - v v^T) = W - (W v) v^T$$

4. **Proof of Perfect Nullification:**
   $$W' v = \left( W - (W v) v^T \right) v = W v - W v (v^T v) = W v - W v (1) = \mathbf{0}$$
   The transformed weight matrix $W'$ has $v$ in its **nullspace (kernel)**. Regardless of what upstream activations produce, vector $v$ contributes **identically zero** to downstream layer computations.

---

## 2. Production Python Circuit Editor Implementation

From `scripts/model_circuit_editor.py`:

```python
import numpy as np
from typing import Tuple

def project_weight_orthogonal_subspace(
    weight_matrix: np.ndarray, 
    behavior_vector: np.ndarray
) -> Tuple[np.ndarray, float]:
    # Surgically removes the projection along behavior_vector from weight_matrix.
    v_norm = np.linalg.norm(behavior_vector)
    if v_norm < 1e-9:
        raise ValueError("Behavior vector norm is zero.")
    v = behavior_vector / v_norm

    W_v = np.dot(weight_matrix, v)
    delta_W = np.outer(W_v, v)
    updated_weight = weight_matrix - delta_W
    spectral_drift = float(np.linalg.norm(delta_W, ord=2))
    return updated_weight, spectral_drift
```
