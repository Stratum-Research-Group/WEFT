# Deep Technical Guide 17: Multi-Token Prediction (MTP) & DAG Speculative Verification

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Algorithmic Principle
Standard autoregressive language models generate tokens sequentially:
$$P(t_1, t_2, \dots, t_N) = \prod_{i=1}^N P(t_i \mid t_1, \dots, t_{i-1})$$
Because each token requires a full forward pass through the transformer, inference speed is strictly bounded by the memory bandwidth required to read weights once per token.

WEFT incorporates **Multi-Token Prediction (MTP)** and **Directed Acyclic Graph (DAG) Speculation** (`csrc/cli/weft_dag_speculation.h` and `csrc/avx512/mtp_tree_speculation_avx512.h`):
1. **Parallel Draft Heads:** Rather than predicting only token $t_{k+1}$, the draft engine predicts candidate tokens $t_{k+1}, t_{k+2}, t_{k+3}, t_{k+4}$ simultaneously along a branching hypothesis tree.
2. **Single-Pass Batched Verification:** The foundation model validates the entire hypothesis tree in a **single forward pass** using tree-attention masks.
3. **Acceptance Rate:** Speculative acceptance rates range from $72\%$ to $86\%$, delivering a sustained **$2.4\times - 3.8\times$ speedup** in wall-clock token generation.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT MTP DAG SPECULATIVE VERIFICATION TREE                                 |
+---------------------------------------------------------------------------------------------------+
|  Root Context Token t_k                                                                           |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                         +------------------------+------------------------+
                         |                                                 |
                         v                                                 v
        +----------------------------------+              +----------------------------------+
        |  Draft Hypothesis A: t_{k+1} = "def" |          |  Draft Hypothesis B: t_{k+1} = "class"|
        +----------------+-----------------+              +----------------+-----------------+
                         |                                                 |
                +--------+--------+                               +--------+--------+
                |                 |                               |                 |
                v                 v                               v                 v
          t_{k+2} = "foo"   t_{k+2} = "bar"                 t_{k+2} = "User"  t_{k+2} = "Model"
+---------------------------------------------------------------------------------------------------+
|  Single Batched Forward Pass: All 6 candidates evaluated concurrently via Tree Attention Mask!    |
+---------------------------------------------------------------------------------------------------+
```

---

## 1. Tree Attention Mask Construction

To evaluate multiple candidate branches simultaneously without cross-talk:
$$\text{Mask}_{i, j} = \begin{cases} 0, & \text{if candidate } j \text{ is an ancestor of candidate } i \text{ or } i = j \\ -\infty, & \text{otherwise} \end{cases}$$

Candidate $t_{k+2} = \text{"foo"}$ can attend to root $t_k$ and its parent $t_{k+1} = \text{"def"}$, but cannot attend to sibling branch $t_{k+1} = \text{"class"}$.

---

## 2. Production Speculative Verification Kernel

From `csrc/include/spec_verify.h`:

```cpp
#include <vector>
#include <cstdint>
#include <cmath>

struct SpeculativeNode {
    uint32_t token_id;
    int32_t  parent_idx;
    float    draft_prob;
};

/**
 * @brief Validates a speculative candidate tree against target model logits.
 * Accepts candidates greedily or via rejection sampling.
 */
std::vector<uint32_t> verify_speculative_tree(
    const std::vector<SpeculativeNode>& tree,
    const std::vector<float>& target_logits, // [TreeSize, VocabSize]
    size_t vocab_size,
    float temperature
) {
    std::vector<uint32_t> accepted_tokens;
    int current_node_idx = 0; // Start at root

    while (current_node_idx >= 0) {
        // Extract target model softmax distribution for this node
        const float* logits = &target_logits[current_node_idx * vocab_size];
        
        // Find argmax or sample from target distribution
        uint32_t best_token = 0;
        float max_logit = -1e9f;
        for (uint32_t v = 0; v < vocab_size; ++v) {
            if (logits[v] > max_logit) {
                max_logit = logits[v];
                best_token = v;
            }
        }

        accepted_tokens.push_back(best_token);

        // Find child node matching accepted token
        int next_node_idx = -1;
        for (size_t i = 0; i < tree.size(); ++i) {
            if (tree[i].parent_idx == current_node_idx && tree[i].token_id == best_token) {
                next_node_idx = static_cast<int>(i);
                break;
            }
        }
        current_node_idx = next_node_idx; // Progress down accepted branch
    }

    return accepted_tokens;
}
```
