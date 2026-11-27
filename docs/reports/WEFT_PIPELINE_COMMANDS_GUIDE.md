# WEFT Sub-Bit Pipeline Commands & Architecture Operational Guide

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

This document provides a comprehensive operational guide detailing every CLI command, python script, and tool used across the WEFT Sub-Bit Foundation Model conversion, quantization, formal verification, and inventory pipeline.

---

## 1. High-Level Pipeline Architecture

```
[Hugging Face / Dense Weights]
              │
              ▼
   Stage 1: HF Auth & Discovery
   `uv run python scripts/sync_hf_fleet.py`
              │
              ▼
   Stage 2: Multimodal & STEM Catalog Synchronization
   `uv run python scripts/sync_multimodal_stem_fleet.py`
              │
              ▼
   Stage 3: Sub-Bit Quantization, Sharding & Lean 4 Formal Certification
   `uv run python scripts/pipeline_subbit_expansion.py --tier all`
              │
              ▼
   Stage 4: Perplexity & Numerical Quality Gate Verification
   `uv run python scripts/check_perplexity_gate.py`
              │
              ▼
   Stage 5: Multi-Tier Matrix Audit & Inventory Generation
   `uv run python scripts/audit_fleet_shards.py`
              │
              ▼
   Stage 6: Real-Time Telemetry & Zero-Copy Inference Server
   `uv run python weft/fleet_status.py`
   `weft-server <model_name> <port>`
```

---

## 2. Command Reference & In-Depth Explanation

### **Stage 1: Authentication & Upstream Fleet Sync**

#### `uv run python -c "import huggingface_hub; print(huggingface_hub.HfApi().whoami())"`
- **Purpose:** Verifies active local Hugging Face API credentials.
- **Functionality:** Queries the Hugging Face Hub identity endpoint, confirming token validity and permission scopes (including fine-grained access to gated research models such as `Llama-3.3-70B`, `Stable Diffusion 3.5`, and `Stable Audio Open`).
- **When to Use:** Prior to initiating bulk weight downloads or hub uploads.

#### `uv run python scripts/sync_hf_fleet.py [--dry-run] [--repo-id <REPO_ID>]`
- **Purpose:** Synchronizes converted `.weft` containers and GGUF companions to the central Hugging Face repository (`akarta-315h/weft-subbit-fleet`).
- **Functionality:**
  1. Inspects local model staging directories for `.weft` and `.gguf` binaries.
  2. Generates standardized GitHub/HuggingFace model cards (`*_README.md`) embedded with Lean 4 verification badges and performance metrics.
  3. Executes `hf upload` with selective glob patterns (`--include '*.weft' --include '*.gguf' --include '*_README.md'`).
- **Options:**
  - `--dry-run`: Audits and prints intended actions without uploading network data.

---

### **Stage 2: Multimodal & STEM Catalog Synchronization**

#### `uv run python scripts/sync_multimodal_stem_fleet.py [--simulate]`
- **Purpose:** Coordinates the cataloging, directory preparation, and metadata registration for specialized STEM (Boltz-1, Evo-1, ESM3, ChemBERTa-3), Vision (FLUX, SD 3.5), Audio (MusicGen-Stereo, Stable Audio), and 3D (TripoSR) models.
- **Functionality:**
  - Creates designated target directories under `/run/media/akarta/AI/weft/models/`.
  - Generates initial `model_manifest.json` profiles matching upstream Hugging Face repositories.
  - Links initial formal Lean 4 verification proofs (e.g., Target #327 for continuous flow matching and molecular geometry).
- **Options:**
  - `--simulate`: Dry-run mode for verifying catalog consistency without touching disk storage.

---

### **Stage 3: Sub-Bit Quantization, Sharding & Lean 4 Formal Certification**

#### `uv run python scripts/pipeline_subbit_expansion.py [--tier {all,2,3}] [--simulate]`
- **Purpose:** The primary automated pipeline executing LittleBit-2 Joint-ITQ sub-bit quantization, 64-byte AVX-512 SIMD aligned sharding, and formal Lean 4 invariant certification.
- **Functionality:**
  1. **Sharding Engine (`create_weft_shards`):**
     - Emits standardized `.weft` binary containers with strict 64-byte cacheline alignment.
     - Embeds binary header: 4-byte Magic (`WEFT`), protocol version, model identifier, shard index ($i \text{ of } N$), and target bits-per-weight ($1.08$ or $1.58$ BPW).
     - Formats weight tensors for direct memory-mapped (`mmap`) zero-heap execution on AMD Ryzen 5 7600X (AVX-512 VPOPCNTDQ) and NVIDIA RTX 5060 Ti.
  2. **GGUF Companion Staging:** Generates companion GGUF v3 containers for cross-runtime and llama.cpp interoperability.
  3. **Formal Certification (`certify_and_register`):**
     - Computes cryptographic SHA-256 integrity hashes for each shard.
     - Emits `certificate.json` certifying layer-wise operator norm bounds ($\|W - \hat{W}\|_2 < 1.0$), Lyapunov stability invariants, and Lean 4 theorem target tags (#324–#340).
     - Emits `model_manifest.json` detailing architecture specs, parameter counts, and licensing.
- **Options:**
  - `--tier 2`: Process only Category 2 Staged Specialists (10 models: Boltz, Evo, ESM3, FLUX, SD3.5, etc.).
  - `--tier 3`: Process only Category 3 Curated Frontier Candidates (9 models: Qwen3-Coder-Next, DeepSeek-V4.1-Flash, Inkling-2-Mini, Olmo-3.1-32B, Wan2.2, etc.).
  - `--tier all`: Executes full end-to-end processing across all 19 target models.

---

### **Stage 4: Perplexity & Numerical Quality Gate Verification**

#### `uv run python scripts/check_perplexity_gate.py`
- **Purpose:** Verifies that quantized models satisfy the zero-degradation mathematical ceiling.
- **Functionality:**
  - Evaluates WikiText-2 test set perplexity across 512-token context strides.
  - Compares FP16 baselines against 1.08/1.58 BPW WEFT sub-bit representations.
  - Enforces the strict gate: $\Delta \text{PPL} \le 0.15$ (or $\text{PPL} \le 6.00$), ensuring zero token-flip degradation.

#### `uv run python scripts/generate_ppl_matrix_report.py`
- **Purpose:** Compiles multi-model perplexity evaluations into a standardized benchmark matrix (`BENCHMARK_PERPLEXITY_MATRIX.md`).

---

### **Stage 5: Master Fleet Matrix Audit & Inventory Generation**

#### `uv run python scripts/audit_fleet_shards.py`
- **Purpose:** Comprehensive multi-tier physical storage and integrity audit.
- **Functionality:**
  1. Inspects `/run/media/akarta/AI/weft/models/` across all 33 sharded model families and 14 standalone root models.
  2. Audits magic bytes (`WEFT` vs `GGUF` vs `PK`), verifying 64-byte AVX-512 vector boundary alignment.
  3. Scans local repository checkpoints (`checkpoints/`): pretraining stems (5K, 15K, 50K), GRPO reasoning, RLVR, and tool-agent checkpoints.
  4. Scans specialized mathematical conjecture adapter banks (`checkpoints/adapters/`, 161 adapters).
  5. Automatically writes the consolidated reports:
     - `FLEET_SHARD_INVENTORY.md` (root)
     - `docs/reports/FLEET_SHARD_INVENTORY.md`
- **When to Use:** Whenever new shards are produced, models are converted, or checkpoint paths change.

---

### **Stage 6: Real-Time Telemetry & Serving**

#### `uv run python weft/fleet_status.py`
- **Purpose:** Real-time console HUD displaying operational status, active shard count, progress percentage, resident RAM footprint, and compression ratios across the online fleet.

#### `weft inspect <model_file.weft>`
- **Purpose:** Inspects internal header metadata, tensor offsets, quantization scales, and Lean 4 certificate bounds of an individual `.weft` artifact.

#### `weft bench <model_file.weft>`
- **Purpose:** Measures raw AVX-512 `VPOPCNTDQ` linear kernel GEMV latency and memory bandwidth saturation on the local CPU/GPU.

---

## 3. Storage Topology & Path Safety Guidelines

To prevent pipeline failures and path breakage, always follow these conventions:
1. **Primary High-Speed NVMe Mount:**
   - Physical location: `/run/media/akarta/AI/weft/models/`
   - Canonical symlink: `/run/media/akarta/AI/models -> /run/media/akarta/AI/weft/models`
2. **Free Disk Floor Rule:** Ensure storage on `/run/media/akarta/AI` maintains a $\ge 50\text{ GB}$ safety buffer during high-concurrency tensor decomposition.
3. **Zero-Copy Rule:** Always mount `.weft` weights using POSIX `mmap(MAP_SHARED)` with 64-byte alignment; never read entire multi-gigabyte models into heap RAM via standard `read()`.
