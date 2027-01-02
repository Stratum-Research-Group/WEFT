import torch
from weft.e8_polytope import nearest_e8, quantize_linear_e8


def test_nearest_e8_membership_and_covering_bound():
    torch.manual_seed(42)
    x = torch.randn(500, 8) * 1.3
    q = nearest_e8(x)

    # Every vector in E8 is either in Z^8 with even sum or in (Z + 0.5)^8 with even sum
    is_int = torch.allclose(q, torch.round(q), atol=1e-6)
    # Check per-row membership
    frac = torch.abs(q - torch.round(q))
    row_is_int = (frac < 1e-5).all(dim=-1)
    row_is_half = (torch.abs(frac - 0.5) < 1e-5).all(dim=-1)
    assert torch.all(row_is_int | row_is_half), "All points must be all-integer or all-half-integer"

    # Coordinate sums must be even integers (in D8 or D8 + 1/2 -> sum of 8 halfs is 4 mod 2 == 0)
    sums = torch.round(q.sum(dim=-1)).to(torch.int64)
    assert torch.all((sums % 2) == 0), "E8 lattice points must have even coordinate sums"

    # Covering radius of E8 at unit integer spacing is 1.0 (dist_sq <= 1.0)
    max_dist_sq = ((x - q) ** 2).sum(dim=-1).max().item()
    assert max_dist_sq <= 1.0 + 1e-5, f"E8 covering radius squared exceeded 1.0: {max_dist_sq}"


def test_e8_quantizer_beats_rank64_hypercube_and_preserves_norm():
    from weft.converter import factorize_linear_layer

    torch.manual_seed(7)
    W = torch.randn(128, 128) * 0.05
    e8_layer = quantize_linear_e8(W)
    sub_layer = factorize_linear_layer(W, base_rank=64, adaptive_rank=False, num_paths=2, itq_iterations=10)

    w_e8 = e8_layer.reconstruct_weight()
    w_sub = sub_layer.reconstruct_weight()

    err_e8 = (torch.norm(W - w_e8) / torch.norm(W)).item()
    err_sub = (torch.norm(W - w_sub) / torch.norm(W)).item()
    cos_e8 = torch.nn.functional.cosine_similarity(W.flatten(), w_e8.flatten(), dim=0).item()
    norm_ratio = (torch.norm(w_e8) / torch.norm(W)).item()

    assert err_e8 < err_sub, f"Expected E8 ({err_e8:.4f}) to beat rank-64 sub-bit ({err_sub:.4f})"
    assert err_e8 < 0.50, f"Expected E8 rel_fro < 0.50, got {err_e8:.4f}"
    assert cos_e8 > 0.85, f"Expected E8 cosine > 0.85, got {cos_e8:.4f}"
    assert 0.2 <= norm_ratio <= 2.0, f"Norm ratio outside [0.2, 2.0]: {norm_ratio:.4f}"

    x = torch.randn(4, 128)
    assert torch.allclose(e8_layer(x), x @ w_e8.t(), atol=1e-5)
