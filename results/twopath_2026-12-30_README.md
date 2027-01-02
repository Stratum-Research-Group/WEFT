# E20 Two-Path Anomaly Reproduction (2026-12-30)

Traceable provenance for the three JSON artifacts in this directory:
- `twopath_2026-12-30_r64p1.json`
- `twopath_2026-12-30_r64p2.json`
- `twopath_2026-12-30_r128p1.json`

## Commits
- Base repo state read for the review: `feat/sub-1gb-roadmap @ 5b5d57e9`
- Device-mismatch fix applied (uncommitted at run time, committed separately immediately after): `fdcee2e` (`weft/converter.py` lines 234–235, 250–252: move `U_b_stored`, `V_b_stored`, `l_f`, `h_f`, `g_f` to `device=device`)
- Evaluation flag + recorded artifacts: `3d6ccdd` (`scripts/eval_wikitext2_ppl.py`: added `--no-adaptive-rank` and logged `adaptive_rank` in `weft_config`)

## Protocol
`Qwen/Qwen2.5-0.5B-Instruct`, WikiText-2-raw test split, `seqlen=512`, `128` non-overlapping windows, `adaptive_rank=False`, `FP16 PPL = 19.0802`.
All three runs used `weft.converter.factorize_linear_layer` with FIX 17's `torch.linalg.lstsq` (no `clamp_min(1e-6)`) and subtraction of reconstructed `W_p` using stored `fp16` scales.

## Results
| File | Config | `bpw` | WEFT PPL | Rel. Frobenius | Quant (s) | Eval (s) |
|---|---|---:|---:|---:|---:|---:|
| `twopath_2026-12-30_r64p1.json` | rank 64, 1 path | `0.1234` | `107,164.99` | `0.9486` | `14.79` | `2.73` |
| `twopath_2026-12-30_r64p2.json` | rank 64, 2 paths | `0.2468` | `452,016.50` | `0.9125` | `22.36` | `2.68` |
| `twopath_2026-12-30_r128p1.json` | rank 128, 1 path | `0.2223` | `101,966.54` | `0.9145` | `16.46` | `2.81` |

## Reading & Status
- **FAIL — E20 stays open, arm C stays blocked.**
- `r64p2 / r128p1` PPL ratio is **`4.433×`** (FAIL threshold `≥ 3.0×`).
- **FIX 17 was a partial cause, not a dead hypothesis:** compared to 25 Nov (`6.475×`), `r64p2` fell **34.8%** (`693,570.94` → `452,016.50`) while `r128p1` fell **4.8%** (`107,119.70` → `101,966.54`). Roughly a third of the path penalty was recovered; two thirds remain.
- **Path mechanism isolated:** at fixed rank 64, adding a second path makes PPL **4.22× worse** (`107,164.99` → `452,016.50`); at fixed 1 path, raising rank to 128 makes it **4.9% better** (`107,164.99` → `101,966.54`).
- **Per-path accounting verified clean:** `u_packed`, `v_packed`, `scale_h`, `scale_l`, and `scale_g` are all per-path `nn.ParameterList`s indexed by `p`, and `reconstruct_weight()` matches `converter.py:253`.
- Relative Frobenius error is saturated (`0.9125`–`0.9486`) and cannot discriminate this effect.
- **Reproducibility note:** `r128p2` reads `375,311.58` in `e20_alpha_and_r128_2027-01-01.json` and `375,279.69` in `e20_attribution_fixed_rank_128_2027-01-01.json` (`~0.00009 nats` apart), so identical configs are slightly non-bit-identical across runs.
