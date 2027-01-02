"""
Weight-Space Programming (WSP) Inspector & Zero-Gradient Repairer for .weft containers.
Inspired by WeightBench (arXiv:2611.18553), VLM Repair (arXiv:2611.23615),
and Bench the Weights (arXiv:2611.37936).
"""
from typing import Any, Dict, List

import numpy as np

from weft.format import WeftModelContainer


def audit_weft_container(container: WeftModelContainer, max_scale: float = 100.0) -> List[Dict[str, Any]]:
    """Scans .weft e8/leech24 layers for NaN/Inf, collapsed (<=0), or spike (>max_scale) scales."""
    findings: List[Dict[str, Any]] = []
    for name, edata in container.e8_layers.items():
        for key in ("block_scale", "scale_h", "scale_g"):
            if key not in edata:
                continue
            arr = np.asarray(edata[key], dtype=np.float32)
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            n_nonpos = int((arr <= 0).sum())
            n_spike = int((np.abs(arr) > max_scale).sum())
            if n_nan or n_inf or n_nonpos or n_spike:
                findings.append({
                    "layer": name,
                    "buffer": key,
                    "nan": n_nan,
                    "inf": n_inf,
                    "nonpos": n_nonpos,
                    "spike": n_spike,
                })
    return findings


def repair_weft_container(container: WeftModelContainer, max_scale: float = 100.0) -> int:
    """Repairs detected scale faults in-place using median/clamped neighbor statistics (0-gradient)."""
    repaired = 0
    for name, edata in container.e8_layers.items():
        for key in ("block_scale", "scale_h", "scale_g"):
            if key not in edata:
                continue
            arr = np.asarray(edata[key], dtype=np.float32)
            bad = np.isnan(arr) | np.isinf(arr) | (arr <= 0) | (np.abs(arr) > max_scale)
            if not np.any(bad):
                continue
            good = arr[~bad]
            fill_val = float(np.median(good)) if good.size > 0 else 1.0
            fill_val = float(np.clip(fill_val, 1e-4, max_scale))
            fixed = arr.copy()
            fixed[bad] = fill_val
            edata[key] = fixed.astype(np.asarray(edata[key]).dtype)
            repaired += int(bad.sum())
    return repaired


def audit_polytope_moe_dead_facets(moe: Any, tol: float = 1e-6) -> List[int]:
    """Returns indices of TropicalPolytopeMoE experts whose facet_a/facet_b norms collapsed below tol."""
    dead: List[int] = []
    for idx, expert in enumerate(getattr(moe, "experts", [])):
        wa = expert.facet_a.weight.detach().abs().max().item()
        wb = expert.facet_b.weight.detach().abs().max().item()
        if wa < tol or wb < tol:
            dead.append(idx)
    return dead


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect and repair .weft containers (WSP)")
    parser.add_argument("weft_file", help="Path to .weft file")
    parser.add_argument("--repair", action="store_true", help="Repair faults in-place")
    parser.add_argument("--max-scale", type=float, default=100.0)
    args = parser.parse_args()

    c = WeftModelContainer.load(args.weft_file)
    findings = audit_weft_container(c, max_scale=args.max_scale)
    print(json.dumps({"findings": findings}, indent=2))
    if args.repair and findings:
        n = repair_weft_container(c, max_scale=args.max_scale)
        c.save(args.weft_file)
        print(f"Repaired {n} entries and saved {args.weft_file}")
