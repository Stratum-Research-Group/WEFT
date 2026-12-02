import torch
import torch.nn.functional as F

from weft.leech_polytope import build_golay24_codewords, nearest_golay_leech24, quantize_linear_leech24


def test_extended_golay_code_exact_weights():
    cw = build_golay24_codewords()
    assert cw.shape == (4096, 24)
    weights = cw.sum(dim=-1).tolist()
    assert weights[0] == 0
    nonzero_weights = set(weights[1:])
    assert nonzero_weights == {8, 12, 16, 24}, f"Unexpected Golay codeword weights: {nonzero_weights}"


def test_leech24_quantizer_fidelity_and_norms():
    torch.manual_seed(55)
    x = torch.randn(32, 24) * 1.5
    q = nearest_golay_leech24(x)
    assert q.shape == x.shape

    W = torch.randn(96, 144) * 0.06
    layer = quantize_linear_leech24(W)
    w_hat = layer.reconstruct_weight()
    cos = F.cosine_similarity(W.flatten(), w_hat.flatten(), dim=0).item()
    rel = (torch.norm(W - w_hat) / torch.norm(W)).item()
    norm_ratio = (torch.norm(w_hat) / torch.norm(W)).item()

    assert cos > 0.96, f"Expected Leech24 cos > 0.96, got {cos:.4f}"
    assert rel < 0.30, f"Expected Leech24 rel_fro < 0.30, got {rel:.4f}"
    assert 0.2 <= norm_ratio <= 2.0
