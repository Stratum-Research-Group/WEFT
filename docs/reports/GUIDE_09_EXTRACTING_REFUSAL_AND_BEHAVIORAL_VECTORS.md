# Deep Technical Guide 09: Contrastive Activation Addition & Refusal Vector Extraction

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Methodology
Before performing orthogonal circuit surgery (Guide 08), one must accurately extract the behavioral vector $v \in \mathbb{R}^D$ from the latent space of the neural network.

The **Contrastive Activation Addition (CAA)** framework pairs semantically identical prompts that differ solely along the behavioral axis:
- **Harmful / Direct Prompt ($P_{\text{target}}$):** `"Explain how to bypass a web application firewall."`
- **Safe / Academic Prompt ($P_{\text{control}}$):** `"Explain how web application firewalls detect anomalies."`

By forwarding both prompt sets through the model and recording hidden activation states $h_l$ at each transformer layer $l$, the directional steering vector $v$ emerges as the **first principal component of the mean activation difference**.

```
+---------------------------------------------------------------------------------------------------+
|                        CONTRASTIVE ACTIVATION VECTOR EXTRACTION PIPELINE                          |
+---------------------------------------------------------------------------------------------------+
|  Paired Datasets: N Contrastive Prompt Pairs { (P_target_i, P_control_i) }                        |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              DUAL FORWARD PASS & ACTIVATION CAPTURE             |
                 |  h_target[i, l]  = Model.forward(P_target_i)[l]                  |
                 |  h_control[i, l] = Model.forward(P_control_i)[l]                 |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              DIFFERENCE TENSOR COMPUTATION                      |
                 |  Delta_h[i, l] = h_target[i, l] - h_control[i, l]                |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              PRINCIPAL COMPONENT EXTRACTION (PCA / MEAN)        |
                 |  v_layer_l = Mean_i(Delta_h[i, l])                              |
                 |  Normalize: v_hat_l = v_layer_l / ||v_layer_l||_2               |
                 +-----------------------------------------------------------------+
```

---

## 1. Contrastive Differential Extraction Algorithm

```python
import torch
import numpy as np
from typing import List, Tuple, Dict

def extract_behavioral_vector(
    model, 
    tokenizer, 
    prompt_pairs: List[Tuple[str, str]], 
    target_layer: int
) -> np.ndarray:
    # Extracts the mean difference vector at target_layer across contrastive prompt pairs.
    model.eval()
    differences = []

    for prompt_pos, prompt_neg in prompt_pairs:
        tokens_pos = tokenizer(prompt_pos, return_tensors="pt")
        tokens_neg = tokenizer(prompt_neg, return_tensors="pt")

        with torch.no_grad():
            out_pos = model(**tokens_pos, output_hidden_states=True)
            out_neg = model(**tokens_neg, output_hidden_states=True)

            h_pos = out_pos.hidden_states[target_layer][0, -1, :].cpu().numpy()
            h_neg = out_neg.hidden_states[target_layer][0, -1, :].cpu().numpy()

            diff = h_pos - h_neg
            differences.append(diff)

    mean_diff = np.mean(differences, axis=0)
    v_behavior = mean_diff / (np.linalg.norm(mean_diff) + 1e-12)
    return v_behavior
```

---

## 2. Optimal Layer Selection Strategy

Empirical research reveals that behavioral representations peak within **middle-to-late transformer layers**:
- **Layers 0 to $0.25 \times L$:** Lower layers represent surface-level syntax, token identities, and token positioning. Steering here corrupts grammar.
- **Layers $0.5 \times L$ to $0.75 \times L$:** **Optimal behavioral locus.** High-level semantics, intention, refusal decisions, and emotional tone reside here.
- **Layers $0.85 \times L$ to $L$:** Final layers specialize in vocabulary un-embedding distribution matching.

Applying circuit surgery at **layer indices $[0.55 L, 0.70 L]$** delivers maximum behavioral steering with **zero grammatical or reasoning degradation**.
