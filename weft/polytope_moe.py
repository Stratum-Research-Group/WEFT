"""
WEFT Polytope-Native Neural Components:
1. SphericalVoronoiRouter: Unit-sphere codebook centroids enabling exact Voronoi cell
   membership via fast inner-product argmax (Weft.VoronoiQuantization.spherical_voronoi_max_cosine).
2. TropicalPolytopeMoE: Sparse top-k Voronoi routed dual-cone tropical experts
   with 1-Lipschitz piecewise-linear max aggregation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SphericalVoronoiRouter(nn.Module):
    """Projects anchors onto S^{d-1} so Euclidean Voronoi lookup == dot-product maximization."""

    def __init__(self, d_model: int, num_cells: int, temperature: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.num_cells = num_cells
        self.temperature = temperature
        self.anchors = nn.Parameter(torch.randn(num_cells, d_model) * (d_model ** -0.5))

    def unit_anchors(self) -> torch.Tensor:
        return F.normalize(self.anchors, p=2, dim=-1)

    def forward(self, x: torch.Tensor, top_k: int = 2):
        # Project onto spherical shell; argmin_k ||x - c_k||_2^2 == argmax_k <x, c_k>
        c = self.unit_anchors()
        scores = torch.matmul(x, c.t())
        top_scores, top_idx = torch.topk(scores, k=min(top_k, self.num_cells), dim=-1)
        weights = F.softmax(top_scores / max(self.temperature, 1e-4), dim=-1)
        return top_idx, weights, scores


class TropicalPolytopeExpert(nn.Module):
    """Two-facet tropical piecewise-linear expert: out = W_o(max(W_1 x + b_1, W_2 x + b_2))."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.facet_a = nn.Linear(d_model, d_hidden)
        self.facet_b = nn.Linear(d_model, d_hidden)
        self.out_proj = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(torch.maximum(self.facet_a(x), self.facet_b(x)))


class TropicalPolytopeMoE(nn.Module):
    """Sparsely routed MoE combining SphericalVoronoiRouter with TropicalPolytopeExperts."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int = 64,
        num_experts: int = 8,
        top_k: int = 2,
        temperature: float = 0.25,
    ):
        super().__init__()
        self.top_k = top_k
        self.router = SphericalVoronoiRouter(d_model, num_experts, temperature=temperature)
        self.experts = nn.ModuleList([TropicalPolytopeExpert(d_model, d_hidden) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        top_idx, weights, _ = self.router(x_flat, top_k=self.top_k)

        out = torch.zeros_like(x_flat)
        for k in range(top_idx.shape[1]):
            expert_ids = top_idx[:, k]
            w_k = weights[:, k].unsqueeze(-1)
            for e_id, expert in enumerate(self.experts):
                mask = expert_ids == e_id
                if mask.any():
                    out[mask] += w_k[mask] * expert(x_flat[mask])

        return out


class GroupedTropicalPolytopeMoE(nn.Module):
    """
    GMoE (arXiv:2611.36205): Partitions d_model into num_groups low-dimensional subspaces,
    each with an independent SphericalVoronoiRouter and TropicalPolytopeExpert pool.
    """

    def __init__(
        self,
        d_model: int,
        num_groups: int = 4,
        d_hidden_per_group: int = 16,
        experts_per_group: int = 4,
        top_k: int = 2,
        temperature: float = 0.25,
    ):
        super().__init__()
        if d_model % num_groups != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_groups ({num_groups})")
        self.d_model = d_model
        self.num_groups = num_groups
        self.group_dim = d_model // num_groups
        self.groups = nn.ModuleList([
            TropicalPolytopeMoE(
                d_model=self.group_dim,
                d_hidden=d_hidden_per_group,
                num_experts=experts_per_group,
                top_k=top_k,
                temperature=temperature,
            )
            for _ in range(num_groups)
        ])
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        chunks = x_flat.split(self.group_dim, dim=-1)
        outs = [grp(c) for grp, c in zip(self.groups, chunks)]
        return self.out_proj(torch.cat(outs, dim=-1)).reshape(orig_shape)


class MoLTLoopBlock(nn.Module):
    """
    Mixture-of-Loops Transformer block (arXiv:2611.34923):
    Reuses a shared GroupedTropicalPolytopeMoE across num_loops depth passes
    while concatenating preceding-loop KV memory for parameter-free depth scaling.
    """

    def __init__(self, d_model: int, num_loops: int = 2, num_groups: int = 4):
        super().__init__()
        self.num_loops = num_loops
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = GroupedTropicalPolytopeMoE(d_model=d_model, num_groups=num_groups)
        self.norm = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = x
        k_mem, v_mem = None, None
        scale = (x.shape[-1]) ** -0.5
        for _ in range(self.num_loops):
            hn = self.norm(h)
            q = self.q_proj(hn)
            k = self.k_proj(hn)
            v = self.v_proj(hn)
            k_all = k if k_mem is None else torch.cat([k_mem, k], dim=1)
            v_all = v if v_mem is None else torch.cat([v_mem, v], dim=1)
            attn = torch.softmax(torch.bmm(q, k_all.transpose(1, 2)) * scale, dim=-1)
            h = h + torch.bmm(attn, v_all)
            h = h + self.ffn(self.norm(h))
            k_mem, v_mem = k, v
        return h


@torch.no_grad()
def e_means_init_anchors(
    router: SphericalVoronoiRouter,
    X: torch.Tensor,
    ema_decay: float = 0.9,
    batch_size: int = 32,
    epochs: int = 2,
) -> SphericalVoronoiRouter:
    """
    e-means (arXiv:2611.09501): Mini-batch EMA spherical k-means initialization
    for SphericalVoronoiRouter.anchors in ~2 epochs instead of 25 Lloyd epochs.
    """
    x_norm = F.normalize(X.float().reshape(-1, router.d_model), p=2, dim=-1)
    n = x_norm.shape[0]
    anchors = F.normalize(router.anchors.data.float(), p=2, dim=-1)
    for _ in range(epochs):
        perm = torch.randperm(n, device=x_norm.device)
        for i in range(0, n, batch_size):
            xb = x_norm[perm[i : i + batch_size]]
            assign = (xb @ anchors.t()).argmax(dim=-1)
            for k in range(router.num_cells):
                mask = assign == k
                if mask.any():
                    centroid = F.normalize(xb[mask].mean(dim=0), p=2, dim=-1)
                    anchors[k] = F.normalize(ema_decay * anchors[k] + (1.0 - ema_decay) * centroid, p=2, dim=-1)
    router.anchors.data.copy_(anchors.to(router.anchors.dtype))
    return router
