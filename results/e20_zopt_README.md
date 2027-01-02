# E20 Activation-Weighted Probes & Quantized Z-Optimal PPL Gate (2027-01-01)

Exact invocations (run from repo root on `feat/sub-1gb-roadmap`):

```bash
.venv/bin/python scripts/eval_e20_activation_3way_split.py
.venv/bin/python scripts/eval_e20_activation_quantized_compare.py
.venv/bin/python scripts/eval_e20_zopt_ppl.py
```

## Artifacts
- `e20_activation_3way_split_2027-01-01.json` — 3-way split (`cap_frob`, `cap_frob_unquant`, `cap_opt*`) across `ridge_frac in [1e-3, 1e-2, 1e-1]` at ranks 64 and 128 (`k_proj`/`v_proj` at rank 128 marked `VACUOUS`).
- `e20_activation_quantized_compare_2027-01-01.json` — quantized `W_1*_q` vs quantized Frobenius `W_1` in the regularized `Z = C + lambda * I` metric (`ridge_frac=1e-2`, `8,192` calibration tokens).
- `e20_zopt_ppl_2027-01-01.json` — 3-family + `k_proj_only` PPL gate comparing `W_0 + W_1` (Frobenius) vs `W_0 + W_1*_q` (Z-optimal) at ranks 64 and 128 (`adaptive_rank=False`, `128` WikiText-2 windows, `seqlen=512`).
