# WEFT Fleet Run Log (Append-Only)

> **Note**: Rows marked `approx` in `Timestamp` were backfilled from session history; `ppl_ratio` is `n/a` where not measured in `rebuild_and_verify_fleet.py`.

| Timestamp | Commit | Model | Mode | Shells | Embed Quant | Distill Steps | Status | Size (MB) | Cos Sim | KL Div | Argmax Agree | PPL Ratio | Artifact SHA256 |
|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `2026-12-08T08:40:00Z (approx)` | `f61b5bb` | `google/gemma-4-E2B-it` | `e8_1bpw_ldlq` | 2 | `pq` | 0 | **PASS** | 2240.47 | 0.9485 | 0.7198 | 60.0% | `n/a` | `n/a` |
| `2026-12-08T09:06:00Z (approx)` | `f61b5bb` | `google/gemma-4-E2B-it` | `subbit` | 1 | `pq` | 10 | **FAIL** | 1356.75 | nan | nan | 0.0% | `n/a` | `n/a` |
| `2026-12-08T10:05:00Z (approx)` | `95dd1c9` | `google/gemma-4-E2B-it` | `subbit` | 1 | `pq` | 10 | **FAIL** | 1356.75 | 0.9898 | 14.7153 | 0.0% | `n/a` | `n/a` |
| `2026-12-08T12:05:00Z (approx)` | `95dd1c9` | `google/gemma-4-E2B-it` | `e8_1bpw_ldlq` | 1 | `pq+int4` | 10 | **PASS** | 1578.84 | 0.9902 | 0.0603 | 100.0% | `n/a` | `n/a` |
| `2026-12-08T13:17:00Z (approx)` | `95dd1c9` | `allenai/DR-Tulu2-4B` | `e8_1bpw_ldlq` | 1 | `pq+int4` | 0 | **FAIL** | 2406.69 | 0.5210 | 6.0244 | 0.0% | `n/a` | `n/a` |
| `2026-12-08T13:25:00Z (approx)` | `6a671b3` | `allenai/DR-Tulu2-4B` | `e8_1bpw_ldlq` | 2 | `pq+int4` | 0 | **FAIL** | 3297.84 | 0.6152 | 0.4222 | 100.0% | `n/a` | `n/a` |
| `2026-12-08T13:37:00Z (approx)` | `fc253ce` | `allenai/DR-Tulu2-4B` | `e8_1bpw_ldlq` | 2 | `pq+int4` | 10 | **FAIL** | 3297.84 | 0.6143 | 0.4276 | 100.0% | `n/a` | `n/a` |
