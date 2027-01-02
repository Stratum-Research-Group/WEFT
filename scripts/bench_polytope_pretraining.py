#!/usr/bin/env python3
"""
Polytope-Native Pretraining Homotopy Benchmark:
Compares dense FP32 MLP vs. TropicalPolytopeMoE + SphericalVoronoiRouter
with temperature-annealed routing on a synthetic multi-regime regression task.
"""
import argparse
import time
from typing import Dict

import torch
import torch.nn as nn

from weft.polytope_moe import (
    GroupedTropicalPolytopeMoE,
    SphericalVoronoiRouter,
    TropicalPolytopeMoE,
    e_means_init_anchors,
)


def run_benchmark(steps: int = 80, batch_size: int = 32, dim: int = 32, top_k: int = 2, seed: int = 42) -> Dict[str, float]:
    torch.manual_seed(seed)
    x = torch.randn(batch_size * 4, dim)
    w_true_a = torch.randn(dim, dim) * 0.5
    w_true_b = torch.randn(dim, dim) * 0.5
    gate = (x[:, 0] > 0).float().unsqueeze(-1)
    y = gate * (x @ w_true_a) + (1.0 - gate) * (x @ w_true_b)

    dense = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
    moe = TropicalPolytopeMoE(d_model=dim, d_hidden=dim * 2, num_experts=4, top_k=top_k)
    gmoe = GroupedTropicalPolytopeMoE(d_model=dim, num_groups=4, d_hidden_per_group=max(8, dim // 2), experts_per_group=4, top_k=top_k)
    router = SphericalVoronoiRouter(d_model=dim, num_cells=4)
    e_means_init_anchors(router, x, epochs=2, batch_size=batch_size)

    opt_dense = torch.optim.AdamW(dense.parameters(), lr=3e-3)
    opt_moe = torch.optim.AdamW(list(moe.parameters()) + list(router.parameters()), lr=3e-3)
    opt_gmoe = torch.optim.AdamW(gmoe.parameters(), lr=3e-3)

    t0 = time.perf_counter()
    dense_loss = 0.0
    for _ in range(steps):
        opt_dense.zero_grad()
        loss = nn.functional.mse_loss(dense(x), y)
        loss.backward()
        opt_dense.step()
        dense_loss = float(loss.item())
    dense_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    moe_loss = 0.0
    for step in range(steps):
        temp = max(0.1, 1.0 - 0.9 * (step / max(1, steps - 1)))
        opt_moe.zero_grad()
        router.temperature = temp
        probs = router(x)[0]
        mean_p = probs.float().mean(dim=0)
        load_bal_loss = 0.01 * (mean_p * mean_p).sum() * probs.shape[-1]
        out = moe(x) + 0.0 * probs.sum()
        loss = nn.functional.mse_loss(out, y) + load_bal_loss
        loss.backward()
        opt_moe.step()
        moe_loss = float(loss.item())
    moe_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    gmoe_loss = 0.0
    for _ in range(steps):
        opt_gmoe.zero_grad()
        loss = nn.functional.mse_loss(gmoe(x), y)
        loss.backward()
        opt_gmoe.step()
        gmoe_loss = float(loss.item())
    gmoe_ms = (time.perf_counter() - t2) * 1000.0

    return {
        "dense_loss": dense_loss,
        "moe_loss": moe_loss,
        "gmoe_loss": gmoe_loss,
        "dense_ms": dense_ms,
        "moe_ms": moe_ms,
        "gmoe_ms": gmoe_ms,
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.sweep:
        results = []
        for d in (32, 64):
            for k in (1, 2, 4):
                r = run_benchmark(steps=args.steps, dim=d, top_k=k)
                r["dim"] = d
                r["top_k"] = k
                results.append(r)
        print(json.dumps(results, indent=2))
        print("\n| dim | top_k | dense_loss | moe_loss | gmoe_loss | dense_ms | moe_ms | gmoe_ms |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in results:
            print(
                f"| {r['dim']} | {r['top_k']} | {r['dense_loss']:.4f} | {r['moe_loss']:.4f} | "
                f"{r['gmoe_loss']:.4f} | {r['dense_ms']:.1f} | {r['moe_ms']:.1f} | {r['gmoe_ms']:.1f} |"
            )
    else:
        res = run_benchmark(steps=args.steps)
        print(f"Dense FP32: loss={res['dense_loss']:.4f}, time={res['dense_ms']:.1f}ms")
        print(f"Polytope MoE: loss={res['moe_loss']:.4f}, time={res['moe_ms']:.1f}ms")
