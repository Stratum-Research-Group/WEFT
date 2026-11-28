# Mechanistic Interpretability, Circuit Surgery & Weight Path Tracing Guide

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

This monograph details the theory, mathematical foundations, and operational CLI tooling for **circuit surgery**, **path attribution**, and **behavioral/personality removal** across both standard neural models (Hugging Face Safetensors, PyTorch checkpoints) and WEFT Sub-Bit architectures.

---

## 1. Theoretical Foundations: How Behaviors Live in Weights

In transformer and recurrent architectures, high-level behaviors (such as specific personas, conversational styles, refusal reflexes, or toxic traits) are not located in a single neuron. Instead, they are represented in two primary ways:

### A. The Linear Representation Hypothesis
High-level concepts are represented as **linear directions in activation space**:
$$\mathbf{z} = \mathbf{W} \mathbf{x} + \mathbf{b}$$
A specific behavioral trait $T$ (e.g., "formal academic tone" vs "casual slang", or "cautious refusal" vs "unfiltered compliance") corresponds to a 1D vector $\mathbf{v} \in \mathbb{R}^d$. When an activation vector $\mathbf{a}$ has a high dot product $\mathbf{a} \cdot \mathbf{v}$, the model exhibits the trait.

### B. Two-Layer MLP Knowledge Storage
In standard transformers (Llama, Qwen, Mistral, Gemma):
- **Attention Layers:** Function as information routing buses, moving tokens and context between positions.
- **MLP / SwiGLU Feed-Forward Networks:** Function as associative key-value key-value memories:
  $$\text{MLP}(\mathbf{x}) = \mathbf{W}_{\text{down}} \cdot \left( \text{SiLU}(\mathbf{W}_{\text{gate}} \mathbf{x}) \odot \mathbf{W}_{\text{up}} \mathbf{x} \right)$$
  Specific facts, personalities, and biases are stored as directions in $\mathbf{W}_{\text{gate}}$ and written back into the residual stream via $\mathbf{W}_{\text{down}}$.

---

## 2. Mathematical Techniques for Modifying Behaviors

```
           [Input Token Activation a]
                       │
                       ▼
         ┌───────────────────────────┐
         │ Contrastive Direction v   │  v = E[a_target] - E[a_neutral]
         └─────────────┬─────────────┘
                       │
                       ▼
 ┌───────────────────────────────────────────────────────────┐
 │       Orthogonal Subspace Projection (Ablation)           │
 │       W_new = W - strength · (W · v_norm) · v_norm^T      │
 └─────────────────────────────┬─────────────────────────────┘
                               │
                               ▼
     [Output Activation a' has ZERO projection onto v]
      ==> Personality / Refusal / Behavior is ELIMINATED
```

### 1. Orthogonal Subspace Projection (Direction Ablation)
To permanently remove a behavior without retraining the model:
1. Identify the target behavioral direction $\mathbf{v}$ (either via contrastive activations or principal singular vectors of the target MLP layers).
2. Normalize the direction: $\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$.
3. Project the weight matrix $\mathbf{W}$ onto the orthogonal complement of $\hat{\mathbf{v}}$:
   $$\mathbf{W}_{\text{ablated}} = \mathbf{W} - \eta \cdot (\mathbf{W} \hat{\mathbf{v}}) \hat{\mathbf{v}}^\top$$
   Where $\eta \in [0.0, 1.0]$ is the ablation strength.
4. **Result:** The model is physically incapable of projecting activations along direction $\mathbf{v}$. The personality or behavior is eliminated, while orthogonal reasoning capabilities remain untouched.

### 2. Path Attribution & Saliency
To trace which layers and heads are responsible for a behavior:
- We compute layer-wise spectral energy $E(\mathbf{W}) = \|\mathbf{W}\|_F$ and variance $\sigma^2(\mathbf{W})$.
- Saliency scoring identifies dominant circuits:
  $$\text{Saliency}(\mathbf{W}) = \|\mathbf{W}\|_F \cdot \sqrt{\text{Var}(\mathbf{W})}$$

### 3. WEFT Sub-Bit Low-Rank Adapter Neutralization
In WEFT Sub-Bit architectures, specific fine-tuned traits, knowledge domains, and stylistic behaviors are isolated inside low-rank adapters ($U V^\top$):
$$W_{\text{eff}} = \alpha \cdot T_{\text{ternary}} + \lambda \cdot (U V^\top)$$
- **Deactivation:** Setting $\lambda = 0.0$ instantly strips the trait with zero matrix multiplication overhead.
- **Inversion:** Setting $\lambda = -1.0$ forces the model to counter-act the trait.

---

## 3. Operational Command Guide

The operational CLI tool is implemented at:
- [`scripts/model_circuit_editor.py`](file:///home/akarta/Projects/0.WiP/Weft/scripts/model_circuit_editor.py)

---

### **Command 1: Tracing Weight Paths & Identifying Dominant Circuits**
Traces the internal circuits across the entire model and ranks the layers with the highest behavioral saliency.

```bash
uv run python scripts/model_circuit_editor.py trace <path_to_model.safetensors> --top-k 10
```
- **What it does:** Scans every tensor, computes spectral Frobenius energy and variance, and identifies whether each pathway is an Attention routing head or an MLP knowledge/personality store.
- **When to use:** Run this first to identify which specific layers to target for surgery.

---

### **Command 2: Surgically Ablating a Personality or Behavioral Path**
Removes a specific behavioral direction using orthogonal projection on targeted MLP or attention layers.

```bash
uv run python scripts/model_circuit_editor.py ablate \
  <input_model.safetensors> \
  --output <ablated_model.safetensors> \
  --filter "mlp.down_proj" \
  --strength 1.0
```
- **Arguments:**
  - `--filter`: Target layer filter (e.g., `mlp.down_proj` targets knowledge stores; `self_attn.o_proj` targets attention routing).
  - `--strength`: $1.0$ for complete elimination, $0.5$ for $50\%$ attenuation.
- **What it does:** Performs singular subspace projection layer-by-layer, neutralizes the dominant activation path, and saves an intact, drop-in replacement Safetensors file.

---

### **Command 3: WEFT Sub-Bit Low-Rank Adapter Surgery**
Directly modifies, scales, or disables specific WEFT low-rank adapters.

```bash
# Cleanly deactivate an adapter path:
uv run python scripts/model_circuit_editor.py adapter \
  checkpoints/adapters/ADAPT-GOLDBACH-001.json \
  --action deactivate

# Attenuate an adapter to 25% strength:
uv run python scripts/model_circuit_editor.py adapter \
  checkpoints/adapters/ADAPT-GOLDBACH-001.json \
  --action attenuate \
  --scale 0.25

# Invert an adapter to counteract a trait:
uv run python scripts/model_circuit_editor.py adapter \
  checkpoints/adapters/ADAPT-GOLDBACH-001.json \
  --action invert
```
- **What it does:** Directly modifies the adapter's spectral scaling factor $\lambda$ in-place with zero latency overhead.
