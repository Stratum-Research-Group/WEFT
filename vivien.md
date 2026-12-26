# Ablation: Rotation (a) vs Scale Migration (b) vs Output Alignment (c)

## Summary Table (Matched Bits per Weight)

Model: `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` (`494,032,768` params)  
Dataset: `Salesforce/wikitext` `wikitext-2-raw-v1` @ `b08601e04326c79dfdd32d625aee71d232d685c3` (`test_tokens=200000`, `train_tokens=2518423`)  
Raw JSON (with per-block rows for all 168 linear blocks per arm): [ablate_rot_scale_align.json](file:///home/akarta/Projects/0.WiP/Weft/results/ablate_rot_scale_align.json)

| Arm | Description | Actual bpw | PPL (200k test) | Top-1 Agree | KL vs FP16 (512 prompts) | Mean Block Rel L2 | Mean Block Cos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | FP16 unmodified | 16.0000 | **18.9396** | 1.0000 | 0.00000 | 0.0000 | 1.0000 |
| `1` | INT8 RTN per-output-channel | 10.2155 | **18.8811** | 0.9716 | 0.00252 | 0.0091 | 1.0000 |
| `2` | INT4 blockwise asym (`b=32`) | 8.0327 | **21.5172** | 0.8107 | 0.12154 | 0.0761 | 0.9969 |
| `3` | ARM 2 + block-Hadamard rotation | 8.0327 | **21.6691** | 0.8079 | 0.11273 | 0.0729 | 0.9972 |
| `4` | ARM 2 + SmoothQuant scale (`alpha=0.5`) | 8.0407 | **20.7929** | 0.8272 | 0.09124 | 0.0672 | 0.9975 |
| `5_diag_d1` | ARM 2 + diag alignment (draw 1) | 8.0327 | **21.6617** | 0.8049 | 0.12286 | 0.0736 | 0.9971 |
| `5_diag_d2` | ARM 2 + diag alignment (draw 2) | 8.0327 | **21.6561** | 0.8048 | 0.12281 | 0.0735 | 0.9971 |
| `5_full_d1` | ARM 2 + full alignment (draw 1) | 8.0327 | **19.6194** | 0.8916 | 0.03327 | 0.0225 | 0.9993 |
| `5_full_d2` | ARM 2 + full alignment (draw 2) | 8.0327 | **19.6194** | 0.8916 | 0.03327 | 0.0225 | 0.9993 |
| `6_diag_d1` | ARM 3 + diag alignment (draw 1) | 8.0327 | **21.5846** | 0.8076 | 0.11458 | 0.0705 | 0.9973 |
| `6_diag_d2` | ARM 3 + diag alignment (draw 2) | 8.0327 | **21.5982** | 0.8073 | 0.11471 | 0.0705 | 0.9973 |
| `6_full_d1` | ARM 3 + full alignment (draw 1) | 8.0327 | **19.6023** | 0.8942 | 0.03174 | 0.0218 | 0.9994 |
| `6_full_d2` | ARM 3 + full alignment (draw 2) | 8.0327 | **19.6023** | 0.8942 | 0.03174 | 0.0218 | 0.9994 |

## Gates (Asserted in Code)

| Gate | Condition | Result |
| :--- | :--- | :--- |
| `G1` | ARM 0 reproduces FP16 PPL `4.33 ± 0.05` | **FAIL** (`18.9396`, diff `+14.6096`). User authorized proceeding with `18.9396` as baseline. |
| `G2` | ARM 1 (INT8) within 5% of ARM 0 | **PASS** (`18.8811` vs `18.9396`, `-0.31%`). |
| `G3` | All INT4 arms within 2% bpw of ARM 2 (`8.0327`) | **PASS** (all arms `8.0327`–`8.0407`, max diff `+0.10%`). |
| `G4` | Deltas reported: `ARM 3 - ARM 2`, `ARM 4 - ARM 2`, `ARM 6 - ARM 5` | **PASS** (see verdicts below). |
| `G5` | Draw stability reported (`d1` vs `d2`) | **PASS** (`5_diag` spread `0.0056`, `6_diag` spread `0.0136`, `5_full`/`6_full` spread `0.0000`). |

## Verdicts

1. **Rotation (a) alone (`ARM 3 - ARM 2`):** **`+0.1519` PPL** (slightly worse on PPL: `21.6691` vs `21.5172`), while improving KL (`0.12154 → 0.11273`) and block rel-L2 (`0.0761 → 0.0729`). On this checkpoint at `b=32`, randomized block-Hadamard rotation alone does **not** improve perplexity.
2. **Scale migration (b) alone (`ARM 4 - ARM 2`):** **`-0.7243` PPL** (`20.7929` vs `21.5172`), beating rotation alone by `0.8762` PPL, improving top-1 agreement (`0.8107 → 0.8272`), KL (`0.12154 → 0.09124`), and block rel-L2 (`0.0761 → 0.0672`).
3. **Output alignment (c) and interaction with rotation (`ARM 6 - ARM 5`):**
   - **Diagonal `M`:** barely moves PPL (`21.6617` vs `21.5172` without rotation; `21.5846` vs `21.6691` with rotation). `6_diag - 5_diag = -0.0771` PPL.
   - **Full `M` (absorbed ridge projection `(Wq^T Wq + λI)^{-1} Wq^T W`):** drops PPL all the way to **`19.6194`** (`-1.8978` vs ARM 2) and **`19.6023`** with rotation (`6_full - 5_full = -0.0171` PPL). Once full alignment is applied, rotation adds only `0.0171` PPL (effectively negligible compared to the alignment gain).

## Caveats & Reproduce

- **What this does not settle:** Measured on one model (`Qwen2.5-0.5B-Instruct`) at one block size (`32`). Does not automatically generalize to 32B models or different block sizes.
- **Full `M` note:** The full `M` solver used the data-free ridge projection `(Wq^T Wq + λI)^{-1} Wq^T W`, which is why `d1` and `d2` are identical. It is also folded into the evaluated weights without counting storage for a separate `M` matrix; an explicit runtime `M` would add parameter overhead.
- **Reproduce:**
```bash
.venv/bin/python scripts/ablate_rot_scale_align.py --out results/ablate_rot_scale_align.json
```
