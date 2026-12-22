#!/usr/bin/env python3
"""
Automated WEFT Fleet Rebuild & Pre/Post Verification Pipeline.

For each HuggingFace model in the fleet:
  1. Fetches/verifies the snapshot in the configured HF cache (`/run/media/akarta/AI/cache/huggingface`).
  2. Runs `evaluate_weft_roundtrip` (chat-templated pre-quantization reference -> `.weft` conversion
     -> zero-leakage reload into HF architecture -> post-quantization logit/KL/top-1/generation check).
  3. Writes the verified `.weft` artifact to `--out-dir` (removing failed artifacts if `--cleanup-failed`).
  4. Emits a consolidated JSON + Markdown report (`docs/FLEET_VERIFICATION_REPORT.md`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.eval_hf_subbit_quality import evaluate_weft_roundtrip


DEFAULT_FLEET: List[str] = [
    "google/gemma-4-E2B-it",
]


def _safe_name(model_id: str) -> str:
    return model_id.split("/")[-1].replace(" ", "_")


def fetch_model_snapshot(model_id: str, local_files_only: bool = False) -> str:
    """Downloads or resolves the HuggingFace model snapshot into the active HF cache."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=model_id, local_files_only=local_files_only)


def write_fleet_report(reports: List[Dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# WEFT Fleet Rebuild & Pre/Post Verification Report\n",
        "| Model | Mode | Shells | Quant/Dense | Status | Size (MB) | Avg Cos Sim | Avg KL Div | Top-1 Match | Top-5 Overlap | Artifact |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in reports:
        status = "PASS" if r.get("passed") else "FAIL"
        shells = r.get("num_shells", r.get("attempt_shells", "n/a"))
        rs = r.get("reload_stats") or {}
        qd = (
            f"{rs.get('quant_replaced', 'n/a')}/{rs.get('dense_restored', 'n/a')}"
            if rs
            else "n/a"
        )
        lines.append(
            f"| `{r.get('model')}` | `{r.get('quant_mode')}` | {shells} | {qd} | **{status}** | "
            f"{r.get('weft_size_mb', 0.0):.2f} | {r.get('avg_cos_sim', 0.0):.4f} | "
            f"{r.get('avg_kl_div', 0.0):.4f} | {r.get('top1_match_rate', 0.0):.1%} | "
            f"{r.get('top5_overlap_rate', 0.0):.1%} | `{r.get('weft_path') or 'n/a'}` |"
        )
    lines.append("")
    lines.append(
        "> Metric notes: `Top-1 Match` is exact argmax agreement (`weft_top1 == fp_top1`). "
        "`Top-5 Overlap` is set intersection fraction (`|fp_top5 & weft_top5| / |fp_top5|`), "
        "not recall@5, so it can be lower than `Top-1 Match`. "
        "`Size (MB)` is the total `.weft` container size including all `dense_restored` tensors "
        "and `num_shells` residual shells (mode name `e8_1bpw_ldlq` does not change when retried with `num_shells > 1`). "
        "In `reload_stats`, `zeroed_parameters` is the pre-restore zero-leakage wipe count (`weft/converter.py:757-767`), "
        "not parameters left zeroed; full restoration holds when `quant_replaced + dense_restored + tied_restored == zeroed_parameters` "
        "(e.g. `248 + 178 + 0 == 426`)."
    )
    lines.append("")
    for r in reports:
        lines.append(f"## `{r.get('model')}` (`{r.get('quant_mode')}`)\n")
        for row in r.get("rows", []):
            lines.append(f"- **Prompt**: `{row['prompt']}`")
            lines.append(
                f"  - cos_sim={row['cos_sim']:.4f}, kl_div={row['kl_div']:.4f}, top1={row['top1_match']}"
            )
            lines.append(f"  - FP16: `{row['fp_gen'][:160]}`")
            lines.append(f"  - WEFT: `{row['weft_gen'][:160]}`")
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_fleet_manifest(reports: List[Dict[str, Any]], manifest_path: Path) -> None:
    """Point 39: Writes a versioned JSON manifest of verified .weft models with SHA256 and metrics."""
    import hashlib

    entries = []
    for r in reports:
        wp = r.get("weft_path")
        sha256 = None
        if wp and Path(wp).exists():
            h = hashlib.sha256()
            with open(wp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            sha256 = h.hexdigest()
        entries.append({
            "model": r.get("model"),
            "mode": r.get("quant_mode"),
            "passed": bool(r.get("passed")),
            "weft_path": wp,
            "weft_size_mb": r.get("weft_size_mb"),
            "sha256": sha256,
            "avg_cos_sim": r.get("avg_cos_sim"),
            "avg_kl_div": r.get("avg_kl_div"),
            "top1_match_rate": r.get("top1_match_rate"),
        })
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"models": entries}, indent=2), encoding="utf-8")


def run_fleet_pipeline(
    models: List[str],
    modes: List[str],
    out_dir: Path,
    report_path: Path,
    min_cos_sim: float = 0.90,
    max_kl_div: float = 1.0,
    max_new_tokens: int = 48,
    num_shells: int = 1,
    max_shells: int = 2,
    u4_scales: bool = False,
    quantize_embeddings: bool = False,
    quantize_embeddings_int4: bool = False,
    quantize_embeddings_pq: bool = False,
    compress_entropy: bool = False,
    distill_steps: int = 0,
    distill_lr: float = 1e-3,
    device: str | None = None,
    local_files_only: bool = False,
    cleanup_failed: bool = True,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: List[Dict[str, Any]] = []
    all_ok = True

    for model_id in models:
        print(f"[fleet] Fetching/verifying HF snapshot: {model_id}", flush=True)
        snap_dir = fetch_model_snapshot(model_id, local_files_only=local_files_only)
        for mode in modes:
            weft_file = out_dir / f"{_safe_name(model_id)}-{mode}.weft"
            final_rep: Dict[str, Any] | None = None
            for shells in range(num_shells, max(num_shells, max_shells) + 1):
                print(
                    f"[fleet] Converting & verifying {model_id} [{mode}, num_shells={shells}] -> {weft_file}",
                    flush=True,
                )
                rep = evaluate_weft_roundtrip(
                    model_id_or_dir=snap_dir,
                    quant_mode=mode,
                    max_new_tokens=max_new_tokens,
                    min_cos_sim=min_cos_sim,
                    max_kl_div=max_kl_div,
                    device=device,
                    out_weft_path=str(weft_file),
                    num_shells=shells,
                    u4_scales=u4_scales,
                    quantize_embeddings=quantize_embeddings,
                    quantize_embeddings_int4=quantize_embeddings_int4,
                    quantize_embeddings_pq=quantize_embeddings_pq,
                    compress_entropy=compress_entropy,
                    distill_steps=distill_steps,
                    distill_lr=distill_lr,
                )
                rep["model"] = model_id
                rep["attempt_shells"] = shells
                final_rep = rep
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if rep["passed"]:
                    print(
                        f"[fleet] PASS {model_id} [{mode}, num_shells={shells}]: "
                        f"cos_sim={rep['avg_cos_sim']:.4f}, kl_div={rep['avg_kl_div']:.4f}",
                        flush=True,
                    )
                    break

                if cleanup_failed and weft_file.exists():
                    weft_file.unlink()
                    rep["weft_path"] = None
                if shells < max_shells:
                    print(
                        f"[fleet] FAIL {model_id} [{mode}, num_shells={shells}] "
                        f"(cos_sim={rep['avg_cos_sim']:.4f} < {min_cos_sim} or kl_div={rep['avg_kl_div']:.4f} > {max_kl_div}); "
                        f"retrying with num_shells={shells + 1}...",
                        flush=True,
                    )

            assert final_rep is not None
            reports.append(final_rep)
            all_ok = all_ok and bool(final_rep["passed"])

    write_fleet_report(reports, report_path)
    json_path = report_path.with_suffix(".json")
    json_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    append_run_log(
        reports=reports,
        run_log_path=report_path.parent / "RUN_LOG.md",
        quantize_embeddings=quantize_embeddings,
        quantize_embeddings_int4=quantize_embeddings_int4,
        quantize_embeddings_pq=quantize_embeddings_pq,
        distill_steps=distill_steps,
    )
    print(f"[fleet] Wrote {report_path}, {json_path}, and appended to {report_path.parent / 'RUN_LOG.md'}", flush=True)
    return all_ok


def append_run_log(
    reports: List[Dict[str, Any]],
    run_log_path: Path,
    quantize_embeddings: bool = False,
    quantize_embeddings_int4: bool = False,
    quantize_embeddings_pq: bool = False,
    distill_steps: int = 0,
) -> None:
    """Append one row per run to a tracked, never-rewritten markdown run log."""
    import hashlib
    import subprocess
    from datetime import datetime, timezone

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    eq_parts = []
    if quantize_embeddings_pq:
        eq_parts.append("pq")
    if quantize_embeddings_int4:
        eq_parts.append("int4")
    elif quantize_embeddings:
        eq_parts.append("int8")
    embed_quant = "+".join(eq_parts) if eq_parts else "fp16"

    run_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not run_log_path.exists():
        header = (
            "# WEFT Fleet Run Log (Append-Only)\n\n"
            "| Timestamp | Commit | Model | Mode | Shells | Embed Quant | Distill Steps | Status | Size (MB) | Cos Sim | KL Div | Argmax Agree | PPL Ratio | Artifact SHA256 |\n"
            "|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|\n"
        )
        run_log_path.write_text(header, encoding="utf-8")

    lines = []
    for rep in reports:
        sha = "n/a"
        wp = rep.get("weft_path")
        if wp and Path(wp).exists():
            h = hashlib.sha256()
            with open(wp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            sha = h.hexdigest()[:16]
        if rep.get("ppl_ratio") is not None:
            ppl_r = f"{rep['ppl_ratio']:.4f}"
        elif rep.get("ppl_invalid_reason"):
            ppl_r = f"invalid ({rep['ppl_invalid_reason']})"
        else:
            ppl_r = "n/a"
        status = "PASS" if rep.get("passed") else "FAIL"
        lines.append(
            f"| `{ts}` | `{commit}` | `{rep['model']}` | `{rep['mode']}` | {rep.get('attempt_shells', '')} | "
            f"`{embed_quant}` | {distill_steps} | **{status}** | {rep['size_mb']:.2f} | "
            f"{rep['avg_cos_sim']:.4f} | {rep['avg_kl_div']:.4f} | {rep['top1_match_rate'] * 100:.1f}% | "
            f"{ppl_r} | `{sha}` |\n"
        )
    with open(run_log_path, "a", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated WEFT fleet rebuild and pre/post verification pipeline")
    parser.add_argument("--models", nargs="+", default=DEFAULT_FLEET, help="HuggingFace model IDs to fetch, convert, and verify")
    parser.add_argument("--modes", nargs="+", default=["e8_ldlq"], help="Quantization modes to build and verify")
    parser.add_argument("--out-dir", default="/run/media/akarta/AI/weft", help="Output directory for verified .weft files")
    parser.add_argument("--report", default="docs/FLEET_VERIFICATION_REPORT.md", help="Markdown report output path")
    parser.add_argument("--min-cos-sim", type=float, default=0.90)
    parser.add_argument("--max-kl-div", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--num-shells", type=int, default=1)
    parser.add_argument("--max-shells", type=int, default=2, help="Auto-escalate num_shells up to this value if the gate fails")
    parser.add_argument("--u4-scales", action="store_true", help="Use 4-bit block scales")
    parser.add_argument("--quantize-embeddings", action="store_true", help="Quantize dense embeddings to row-wise int8")
    parser.add_argument("--quantize-embeddings-int4", action="store_true", help="Quantize dense embeddings to row-wise int4")
    parser.add_argument("--quantize-embeddings-pq", action="store_true", help="Product-Quantize (PQ) dense embeddings for <1GB builds")
    parser.add_argument("--compress-entropy", action="store_true", help="Zlib-compress quantized payloads")
    parser.add_argument("--distill-steps", type=int, default=0, help="Optional end-to-end KL scale distillation steps")
    parser.add_argument("--distill-lr", type=float, default=1e-3, help="Learning rate for KL scale distillation")
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-files-only", action="store_true", help="Do not contact HF Hub; use cached snapshots only")
    parser.add_argument("--keep-failed", action="store_true", help="Keep .weft artifacts even if the verification gate fails")
    args = parser.parse_args()

    ok = run_fleet_pipeline(
        models=args.models,
        modes=args.modes,
        out_dir=Path(args.out_dir),
        report_path=Path(args.report),
        min_cos_sim=args.min_cos_sim,
        max_kl_div=args.max_kl_div,
        max_new_tokens=args.max_new_tokens,
        num_shells=args.num_shells,
        max_shells=args.max_shells,
        u4_scales=args.u4_scales,
        quantize_embeddings=args.quantize_embeddings,
        quantize_embeddings_int4=args.quantize_embeddings_int4,
        quantize_embeddings_pq=args.quantize_embeddings_pq,
        compress_entropy=args.compress_entropy,
        distill_steps=args.distill_steps,
        distill_lr=args.distill_lr,
        device=args.device,
        local_files_only=args.local_files_only,
        cleanup_failed=not args.keep_failed,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
