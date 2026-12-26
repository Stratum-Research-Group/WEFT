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
| `5_diag_d1` | ARM 2 + diag alignment (draw 1) | 8.0407 (+0.0080) | **21.6617** | 0.8049 | 0.12286 | 0.0736 | 0.9971 |
| `5_diag_d2` | ARM 2 + diag alignment (draw 2) | 8.0407 (+0.0080) | **21.6561** | 0.8048 | 0.12281 | 0.0735 | 0.9971 |
| `5_full_d1` | ARM 2 + full weight-space ridge proj (d1) | 30.1659 (+22.1332 FP16) / 13.5660 (+5.5333 INT4) | **19.6194** | 0.8916 | 0.03327 | 0.0225 | 0.9993 |
| `5_full_d2` | ARM 2 + full weight-space ridge proj (d2) | 30.1659 (+22.1332 FP16) / 13.5660 (+5.5333 INT4) | **19.6194** | 0.8916 | 0.03327 | 0.0225 | 0.9993 |
| `6_diag_d1` | ARM 3 + diag alignment (draw 1) | 8.0407 (+0.0080) | **21.5846** | 0.8076 | 0.11458 | 0.0705 | 0.9973 |
| `6_diag_d2` | ARM 3 + diag alignment (draw 2) | 8.0407 (+0.0080) | **21.5982** | 0.8073 | 0.11471 | 0.0705 | 0.9973 |
| `6_full_d1` | ARM 3 + full weight-space ridge proj (d1) | 30.1659 (+22.1332 FP16) / 13.5660 (+5.5333 INT4) | **19.6023** | 0.8942 | 0.03174 | 0.0218 | 0.9994 |
| `6_full_d2` | ARM 3 + full weight-space ridge proj (d2) | 30.1659 (+22.1332 FP16) / 13.5660 (+5.5333 INT4) | **19.6023** | 0.8942 | 0.03174 | 0.0218 | 0.9994 |

## Gates (Asserted in Code)

| Gate | Condition | Result |
| :--- | :--- | :--- |
| `G1` | ARM 0 reproduces FP16 PPL `4.33 ± 0.05` | **FAIL** (`18.9396`, diff `+14.6096`). User authorized proceeding with `18.9396` as baseline. |
| `G2` | ARM 1 (INT8) within 5% of ARM 0 | **PASS** (`18.8811` vs `18.9396`, `-0.31%`). |
| `G3` | All INT4 arms within 2% bpw of ARM 2 (`8.0327`) | **PASS** for `3`, `4`, `5_diag`, `6_diag` (`8.0327`–`8.0407`). **FAIL** for `5_full` / `6_full` once correction matrices are counted (`30.1659` bpw FP16 / `13.5660` bpw INT4). |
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
- **G1 diagnosis:** Grepping the repo for `4.33` found only Lean 4 compiler version `v4.33.1` in `docs/` — no FP16 perplexity `4.33` exists in this repo's `results/`, `docs/`, or `scripts/`. `18.9396` is the measured `Qwen/Qwen2.5-0.5B-Instruct` FP16 PPL on `wikitext-2-raw-v1` (200k test tokens, `seq_len=512`).
- **Correction-matrix byte accounting (`494,032,768` params):**
  - `diag M` (`in_f` per block): `245,760` elements = `+491,520` bytes (`+0.0080` bpw) in FP16 → `8.0407` bpw (**PASSES G3**).
  - `full M` (`in_f × in_f` per block): `683,409,408` elements (1.38× the entire model) = `+1,366,818,816` bytes (`+22.1332` bpw) in FP16 → `30.1659` bpw, or `+341,704,704` bytes (`+5.5333` bpw) in INT4 → `13.5660` bpw (**FAILS G3**).
- **Full `M` interpretation:** The `5_full` / `6_full` arms solved `(Wq^T Wq + λI)^{-1} (Wq^T W)`, which is a **data-free weight-space ridge projection** (explaining why `d1` and `d2` have `0.0000` spread), not activation-fitted output alignment. Recovering 74% of the PPL gap (`21.52 → 19.62` vs FP16 `18.94`) with `full M` spends uncounted storage far exceeding the ARM 2 budget. The `diag M` result stands on its own: diagonal correction barely moves PPL, showing the INT4 error is not a per-channel scale error.
- **Reproduce:**
```bash
.venv/bin/python scripts/ablate_rot_scale_align.py --out results/ablate_rot_scale_align.json
```

## Rank Sweep of Ridge Correction `M - I`

Script: [sweep_m_rank.py](file:///home/akarta/Projects/0.WiP/Weft/scripts/sweep_m_rank.py) | Raw JSON: [m_rank_sweep.json](file:///home/akarta/Projects/0.WiP/Weft/results/m_rank_sweep.json)  
Baseline: FP16 PPL = `18.9396` (`16.0000` bpw), ARM 2 (`r=0`) PPL = `21.5172` (`8.0327` bpw), gap = `2.5776`.

| Rank `r` | PPL (200k test) | Gap Recovered | `+bpw` (FP16) | Total bpw (FP16) | `+bpw` (INT8) | Total bpw (INT8) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` (ARM 2) | 21.5172 | 0.00% | 0.0000 | 8.0327 | 0.0000 | 8.0327 |
| `8` | 21.4679 | 1.91% | +0.1273 | 8.1601 | +0.0637 | 8.0964 |
| `16` | 21.4070 | 4.28% | +0.2547 | 8.2874 | +0.1273 | 8.1601 |
| `32` | 21.3194 | 7.68% | +0.5094 | 8.5421 | +0.2547 | 8.2874 |
| `64` | 20.9863 | 20.60% | +1.0188 | 9.0515 | +0.5094 | 8.5421 |
| `128` | 20.8015 | 27.77% | +2.0376 | 10.0703 | +1.0188 | 9.0515 |
| `256` | 20.5696 | 36.76% | +4.0752 | 12.1079 | +2.0376 | 10.0703 |
| `512` | 20.3645 | 44.72% | +7.6155 | 15.6482 | +3.8077 | 11.8404 |
| `full` | 19.6203 | 73.59% | +22.1332 | 30.1660 | +11.0666 | 19.0993 |

**Conclusion:** The correction is **not low-rank**. At `r=64` it recovers only `20.60%` of the gap at `+1.0188` bpw (FP16). By `r=128` (`10.0703` bpw) it is still `1.92` PPL worse than plain INT8 (`18.8811` at `10.2155` bpw). At `r=512` (`15.6482` bpw, nearly FP16 size) it recovers only `44.72%`. The off-diagonal INT4 quantization error is spread across the full matrix.

## Salient-Channel Mixed-Precision Arm

Script: [eval_salient_channels.py](file:///home/akarta/Projects/0.WiP/Weft/scripts/eval_salient_channels.py) | Raw JSON: [salient_channels.json](file:///home/akarta/Projects/0.WiP/Weft/results/salient_channels.json)  
Keeps the top-`k%` highest-magnitude input channels (calibration split, `seed=101`, `256` seqs) in FP16 and the rest in INT4 blockwise asymmetric (`b=32`).

| Salient FP16 | PPL (200k test) | Gap Recovered | `+bpw` | Total bpw | Salient Cols |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0.0%` (ARM 2) | 21.5172 | 0.00% | 0.0000 | 8.0327 | 0 |
| `0.5%` | **20.5651** | **36.94%** | **+0.0400** | 8.0728 | 1,152 |
| `1.0%` | **20.4752** | **40.42%** | **+0.0875** | 8.1202 | 2,472 |
| `2.0%` | **20.3216** | **46.38%** | **+0.1744** | 8.2071 | 4,920 |

**Verdict:** Salient-channel mixed precision beats every other INT4-budget method tested (`20.3216` PPL at `8.2071` bpw vs SmoothQuant `20.7929`, rotation `21.6691`, diag alignment `21.6617`, and `r=512` ridge correction `20.3645` at `15.6482` bpw — **44× less added overhead** than `r=512`). It still trails plain INT8 (`18.8811` PPL at `10.2155` bpw) by `1.44` PPL at `2.01` fewer bits per weight.
