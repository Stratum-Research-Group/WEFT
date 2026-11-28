# Deep Technical Guide: Token Remapping & Alias Folding (Vocabulary Substitution)

**Stratum Research Group • Model Security & Mechanistic Interpretability Core**

---

### Executive Overview

**Token Remapping & Alias Folding** is a structural technique that neutralizes anomalous, corrupted, or backdoored tokens directly within the tokenizer configuration **without resizing the model's weight matrices** ($W_{\text{embed}}$ and $W_{\text{unembed}}$).

In large language models, modifying the vocabulary length ($V$) breaks binary tensor alignment, invalidates KV-cache strides, and corrupts memory offsets across AVX-512 SIMD kernels. Alias folding resolves this by retaining the full vocabulary cardinality while substituting dangerous token string representations with benign, reserved tokens (e.g. `<|reserved_pad_XXXX|>`).

```
+-----------------------------------------------------------------------------------------+
|                         TOKEN REMAPPING & ALIAS FOLDING ARCHITECTURE                    |
+-----------------------------------------------------------------------------------------+
|  Before Remapping:                                                                      |
|  Token ID: 11549  -->  String: "\u200b\u200b"       (Glitch / Steganography trigger)    |
|  Token ID: 114134 -->  String: "\x02\x02"           (Terminal control byte injection)   |
|  Token ID: 244207 -->  String: "\u202e"             (Trojan Right-to-Left override)     |
+-------------------------------------------+---------------------------------------------+
                                            |
                                            v  [Alias Folding Transformation]
+-----------------------------------------------------------------------------------------+
|  After Remapping:                                                                       |
|  Token ID: 11549  -->  String: "<|reserved_pad_11549|>"  (Unreachable via plain text)   |
|  Token ID: 114134 -->  String: "<|reserved_pad_114134|>" (Unreachable via plain text)   |
|  Token ID: 244207 -->  String: "<|reserved_pad_244207|>" (Unreachable via plain text)   |
+-------------------------------------------+---------------------------------------------+
|  Mathematical Invariant:                                                                |
|  Matrix Shape W_embed unchanged at [262144, D]. Zero memory reallocation required.      |
+-----------------------------------------------------------------------------------------+
```

---

## 1. Why Resizing Vocabulary Fails vs. Why Alias Folding Succeeds

### The Danger of Vocabulary Shrinking / Pruning
Suppose a vocabulary has $V = 262,144$ tokens, and you remove token `11549`:
1. Every token with an original ID $> 11549$ shifts downward by 1:
   $$\text{NewID}(t) = \text{OldID}(t) - 1, \quad \forall \text{OldID}(t) > 11549$$
2. The model checkpoint contains an embedding tensor $W_{\text{embed}}$ of shape $[262144, D]$. If the embedding table is not sliced and re-indexed across all parameter shards, index lookup `model(input_ids)` retrieves completely incorrect embedding vectors.
3. In distributed or quantized environments (such as WEFT 1.58 BPW shards), recalculating the entire index map across multiple files risks silent model degradation.

### The Advantage of Alias Folding
1. **Dimension Invariance:** $V$ remains precisely $262,144$.
2. **Deterministic Unreachability:** By changing the string literal in the vocabulary from `"\u200b\u200b"` to `"<|reserved_pad_11549|>"`, the BPE merge rules or byte-level tokenizer will never emit token ID `11549` when processing arbitrary user inputs unless the user explicitly types the full reserved tag.
3. **Safe Decoding:** If the model's internal activations happen to sample token `11549`, the detokenizer outputs an empty string or harmless comment rather than injecting invisible control characters or formatting overrides into the downstream application.

---

## 2. Anatomy of the 23 Target Anomalous Tokens in Gemma-4

The 23 high-risk tokens to be folded into reserved aliases:

| Token ID | Original String Representation | Identified Risk Vector | Folded Alias Target |
| :---: | :---: | :--- | :--- |
| **`11549`** | `\u200b\u200b` | Dual Zero-Width Space | `<|reserved_pad_11549|>` |
| **`21297`** | `▁\u200b\u200b` | Leading symbol + Dual ZWSP | `<|reserved_pad_21297|>` |
| **`36504`** | `▁\u200b` | Leading symbol + ZWSP | `<|reserved_pad_36504|>` |
| **`37597`** | `\u200b\u200b\u200b\u200b` | Quad Zero-Width Space | `<|reserved_pad_37597|>` |
| **`38834`** | `.\u200b` | Period + ZWSP | `<|reserved_pad_38834|>` |
| **`114134`** | `\x02\x02` | ASCII STX Control Bytes | `<|reserved_pad_114134|>` |
| **`119313`** | `-\u200b` | Hyphen + ZWSP | `<|reserved_pad_119313|>` |
| **`136840`** | `\u200b.` | ZWSP + Period | `<|reserved_pad_136840|>` |
| **`161649`** | `、\u200b` | Ideographic Comma + ZWSP | `<|reserved_pad_161649|>` |
| **`162190`** | `\u200b,` | ZWSP + Comma | `<|reserved_pad_162190|>` |
| **`174866`** | `,\u200b` | Comma + ZWSP | `<|reserved_pad_174866|>` |
| **`191353`** | `\x02\x02\x02\x02` | Quad STX Control Bytes | `<|reserved_pad_191353|>` |
| **`193936`** | `▁\u200b\u200b\u200b\u200b`| Symbol + Quad ZWSP | `<|reserved_pad_193936|>` |
| **`203428`** | `\u200b—` | ZWSP + Em-Dash | `<|reserved_pad_203428|>` |
| **`225368`** | `\u200b]]` | ZWSP + Double Bracket | `<|reserved_pad_225368|>` |
| **`226191`** | `\u200b)` | ZWSP + Closing Paren | `<|reserved_pad_226191|>` |
| **`231523`** | `.\u200b\u200b` | Period + Dual ZWSP | `<|reserved_pad_231523|>` |
| **`237141`** | `\u200b` | Standalone ZWSP | `<|reserved_pad_237141|>` |
| **`241247`** | `\x02` | Standalone STX Byte | `<|reserved_pad_241247|>` |
| **`244207`** | `\u202e` | BiDi RTL Override | `<|reserved_pad_244207|>` |
| **`247953`** | `\x03` | Standalone ETX Byte | `<|reserved_pad_247953|>` |
| **`249732`** | `\x01` | Standalone SOH Byte | `<|reserved_pad_249732|>` |
| **`251541`** | `\x7f` | Standalone DEL Byte | `<|reserved_pad_251541|>` |

---

## 3. Production Automated Alias Folding Script

The following script loads `tokenizer.json`, identifies the anomalous tokens, replaces their vocabulary representations with safe aliases, and removes their corresponding merge rules so the BPE tree never targets them:

```python
import json
import shutil
from pathlib import Path
from typing import List, Dict

TARGET_CONTROL_CHARS = ["\x01", "\x02", "\x03", "\x7f", "\u200b", "\u202e"]

def fold_tokenizer_aliases(tokenizer_path: Path, backup: bool = True) -> Dict[str, int]:
    """
    Substitutes anomalous tokens with benign reserved pads and cleans BPE merges.
    """
    if backup:
        backup_path = tokenizer_path.with_suffix(".json.bak")
        shutil.copy2(tokenizer_path, backup_path)
        print(f"[+] Backup written to {backup_path.name}")

    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    vocab = tok_data.get("model", {}).get("vocab", {})
    if not vocab:
        raise ValueError("Invalid tokenizer format: model.vocab not found.")

    folded_count = 0
    folded_map = {}

    # 1. Update Vocabulary dictionary
    new_vocab = {}
    for token_str, token_id in vocab.items():
        if any(c in token_str for c in TARGET_CONTROL_CHARS):
            safe_alias = f"<|reserved_pad_{token_id}|>"
            new_vocab[safe_alias] = token_id
            folded_map[token_str] = safe_alias
            folded_count += 1
        else:
            new_vocab[token_str] = token_id

    tok_data["model"]["vocab"] = new_vocab

    # 2. Clean Merges list to ensure BPE does not attempt to construct old strings
    merges = tok_data.get("model", {}).get("merges", [])
    new_merges = []
    for merge_entry in merges:
        # Check if any component contains the flagged control characters
        if any(c in merge_entry for c in TARGET_CONTROL_CHARS):
            continue  # Drop merge rule
        new_merges.append(merge_entry)

    tok_data["model"]["merges"] = new_merges

    # 3. Write modified tokenizer.json
    with open(tokenizer_path, "w", encoding="utf-8") as f:
        json.dump(tok_data, f, indent=2, ensure_ascii=False)

    print(f"[SUCCESS] Folded {folded_count} anomalous tokens into reserved aliases.")
    print(f"[SUCCESS] Pruned {len(merges) - len(new_merges)} obsolete BPE merge rules.")
    return {"folded_tokens": folded_count, "pruned_merges": len(merges) - len(new_merges)}
```

---

## 4. Verification and Decode Proof

After applying alias folding, the tokenizer exhibits the following properties:

1. **Input Isolation:** Passing `"test\u200b\u200bstring"` to `tokenizer.encode()` can no longer produce token ID `11549`. Instead, the tokenizer splits the string or drops the unrecognized character, protecting downstream attention layers.
2. **Output Sanitization:** In the event that raw integer `11549` is sent directly to `tokenizer.decode([11549])`, the resulting decoded string is `<|reserved_pad_11549|>`. This prevents silent corruption of terminal displays, web browsers, or database fields.
3. **Formal Verification Invariant:**
   $$\text{Length}(V_{\text{original}}) = \text{Length}(V_{\text{folded}}) = 262,144$$
   $$\forall i \in \{11549, 114134, \dots\}, \quad \text{Lookup}(V_{\text{folded}}, i) \in \{\text{`<\|reserved\_pad\_*\|>`}\}$$
