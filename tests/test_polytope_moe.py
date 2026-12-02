import torch
import torch.nn.functional as F

from weft.polytope_moe import SphericalVoronoiRouter, TropicalPolytopeMoE


def test_spherical_voronoi_router_matches_brute_force_euclidean_voronoi():
    torch.manual_seed(17)
    d, num_cells = 64, 16
    router = SphericalVoronoiRouter(d_model=d, num_cells=num_cells)
    x = torch.randn(500, d)

    with torch.no_grad():
        top_idx, _, _ = router(x, top_k=1)
        anchors = router.unit_anchors()  # normalized on S^{d-1}
        # Brute force L2^2 distance ||x - c_k||_2^2
        dists = ((x.unsqueeze(1) - anchors.unsqueeze(0)) ** 2).sum(dim=-1)
        l2_argmin = torch.argmin(dists, dim=-1)

    assert torch.equal(top_idx.squeeze(-1), l2_argmin), (
        "Spherical Voronoi max-cosine router must match Euclidean Voronoi argmin 100% of the time"
    )


def test_tropical_polytope_moe_trains_cleanly():
    torch.manual_seed(31)
    d_model = 16
    model = TropicalPolytopeMoE(d_model=d_model, d_hidden=32, num_experts=4, top_k=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randn(64, d_model)
    target = torch.tanh(x @ torch.randn(d_model, d_model) * 0.5)

    initial_loss = F.mse_loss(model(x), target).item()
    for _ in range(40):
        opt.zero_grad()
        loss = F.mse_loss(model(x), target)
        loss.backward()
        opt.step()
    final_loss = F.mse_loss(model(x), target).item()
    assert final_loss < 0.5 * initial_loss, f"TropicalPolytopeMoE failed to fit: {initial_loss:.4f} -> {final_loss:.4f}"
