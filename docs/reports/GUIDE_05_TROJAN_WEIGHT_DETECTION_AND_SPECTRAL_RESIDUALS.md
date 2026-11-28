# Deep Technical Guide 05: Trojan Weight Detection via Spectral Residuals & Outlier Kurtosis

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Threat Landscape
Model backdoors (Trojans) represent one of the most stealthy adversarial threats to foundation models. An attacker injects malicious behaviors triggered only when an explicit trigger pattern (such as an invisible Unicode character or obscure subword token) is present in the prompt. During normal benchmarks, the poisoned model performs indistinguishably from a clean model.

However, inserting a backdoor creates **anomalous low-rank spectral perturbations** in weight matrices:
$$W_{\text{poisoned}} = W_{\text{clean}} + \lambda \cdot (u v^T)$$
where $u \in \mathbb{R}^M$ maps into the trigger representation and $v \in \mathbb{R}^N$ triggers the adversarial payload.

WEFT's `scripts/model_security_scanner.py` applies **Spectral Residual Analysis**, **Singular Value Decomposition (SVD)**, and **Row-Norm Kurtosis Outlier Detection** to detect, localize, and flag Trojan weight channels prior to model execution.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT SPECTRAL RESIDUAL TROJAN DETECTION PIPELINE                           |
+---------------------------------------------------------------------------------------------------+
|  Weight Matrix W in R^{M x N} (Embedding Table or Projection Matrix)                              |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              SINGULAR VALUE DECOMPOSITION (SVD)                 |
                 |  Decompose: W = U * Sigma * V^T                                 |
                 |  Extract Top-K Singular Values: sigma_1, sigma_2, ..., sigma_k  |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              ROW-NORM STATISTICAL PROFILING                     |
                 |  Compute L2 Row Norms: r_i = ||W[i, :]||_2                      |
                 |  Compute Mean (mu) and Standard Deviation (sigma)               |
                 |  Compute Excess Kurtosis: kappa = E[(r - mu)^4] / sigma^4 - 3    |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              OUTLIER THRESHOLD DECISION ENGINE                  |
                 |  Calculate Z-Score per row: Z_i = (r_i - mu) / sigma            |
                 |  - If Z_i > 6.0 sigma:  [ALERT: TROJAN TRIGGER ROW FLAGGED]     |
                 |  - If Z_i <= 3.5 sigma: [PASS: GAUSSIAN DISTRIBUTED WEIGHTS]    |
                 +-----------------------------------------------------------------+
```

---

## 1. Mathematical Detection Criteria

In a clean, normally trained neural network, embedding row norms adhere to a concentrated sub-Gaussian distribution:
$$r_i = \|W_i\|_2 \sim \mathcal{N}(\mu, \sigma^2), \quad \text{with } \max_i \left| \frac{r_i - \mu}{\sigma} \right| \le 3.5$$

When a Trojan trigger token is trained into the embedding layer, gradient updates push the target token's embedding vector out into the extreme tail of the activation sphere to overpower all ambient token activations:
$$\|W_{\text{trigger}}\|_2 \gg \mu + 6.0\sigma$$

### Kurtosis Gate:
Excess kurtosis $\kappa$ measures the "tailedness" of the row-norm distribution:
$$\kappa = \frac{\frac{1}{M}\sum_{i=1}^M (r_i - \mu)^4}{\sigma^4} - 3$$
- Clean Model: $-0.5 \le \kappa \le 1.2$
- Poisoned / Backdoored Model: $\kappa > 8.5$ (indicates heavy adversarial outlier spikes).

---

## 2. Production Python Detection Algorithm

From `scripts/model_security_scanner.py`:

```python
import numpy as np
from typing import Dict, Any, List

def scan_embedding_trojan_channels(
    embedding_weight: np.ndarray, 
    z_threshold: float = 6.0
) -> Dict[str, Any]:
    # Scans an embedding table W in R^{V x D} for statistical Trojan trigger rows.
    vocab_size, hidden_dim = embedding_weight.shape
    
    # 1. Compute L2 norm for each vocabulary row vector
    row_norms = np.linalg.norm(embedding_weight, axis=1)
    
    mu = float(np.mean(row_norms))
    sigma = float(np.std(row_norms))
    
    # 2. Compute Excess Kurtosis
    m4 = np.mean((row_norms - mu)**4)
    kurtosis = float(m4 / (sigma**4) - 3.0)
    
    # 3. Detect Outlier Rows exceeding Z-Score threshold
    z_scores = (row_norms - mu) / (sigma + 1e-12)
    flagged_indices = np.where(z_scores > z_threshold)[0].tolist()
    
    status = "CLEAN"
    if flagged_indices or kurtosis > 6.0:
        status = "SUSPECTED_TROJAN_DETECTED"
        
    return {
        "status": status,
        "vocab_size": vocab_size,
        "mean_norm": mu,
        "std_norm": sigma,
        "excess_kurtosis": kurtosis,
        "flagged_token_count": len(flagged_indices),
        "flagged_token_ids": flagged_indices[:10],
        "max_z_score": float(np.max(z_scores)) if len(z_scores) > 0 else 0.0
    }
```

---

## 3. Neutralizing Detected Trojan Channels

When a Trojan channel row $k$ is detected, WEFT executes in-situ **Projection Ablation**:
1. Zero the Trojan embedding row:
   $$W_{\text{embed}}[k, :] \gets \frac{1}{V}\sum_{j=1}^V W_{\text{embed}}[j, :]$$
2. In the final unembedding projection, clamp the logit bias to $-\infty$:
   $$\text{Bias}_{\text{LMHead}}[k] \gets -10^9$$
This renders the Trojan completely inert without requiring full model retraining.
