import torch
from weft.e8_polytope import quantize_linear_e8, quantize_linear_e8_incoherent
from weft.incoherence_rotation import (
    apply_incoherence_transform,
    choose_block_dim,
    invert_incoherence_transform,
    make_rademacher_signs,
)


def test_hadamard_incoherence_exact_involution_and_norm():
    torch.manual_seed(0)
    x = torch.randn(16, 128)
    s = make_rademacher_signs(128, seed=42)
    bdim = choose_block_dim(128, max_block=32)
    y = apply_incoherence_transform(x, s, block_dim=bdim)
    x_rec = invert_incoherence_transform(y, s, block_dim=bdim)
    assert torch.allclose(x_rec, x, atol=1e-5)
    assert torch.allclose(torch.norm(y, dim=-1), torch.norm(x, dim=-1), rtol=1e-5)


def test_incoherent_e8_crushes_extreme_channel_outliers():
    torch.manual_seed(11)
    W = torch.randn(64, 128) * 0.05
    # Inject severe 40x channel outliers in two columns of W
    W[:, 0] *= 40.0
    W[:, 37] *= 35.0
    x = torch.randn(32, 128)

    plain_e8 = quantize_linear_e8(W, lattice_gain=1.5)
    inc_e8 = quantize_linear_e8_incoherent(W, lattice_gain=1.5, seed=7)

    err_plain = (torch.norm(W - plain_e8.reconstruct_weight()) / torch.norm(W)).item()
    err_inc = (torch.norm(W - inc_e8.reconstruct_weight()) / torch.norm(W)).item()
    out_err_plain = (torch.norm(x @ W.t() - plain_e8(x)) / torch.norm(x @ W.t())).item()
    out_err_inc = (torch.norm(x @ W.t() - inc_e8(x)) / torch.norm(x @ W.t())).item()

    assert err_inc < 0.55 * err_plain, f"Incoherent E8 should cut outlier error sharply: plain={err_plain:.4f}, inc={err_inc:.4f}"
    assert out_err_inc < 0.65 * out_err_plain, f"Output error plain={out_err_plain:.4f}, inc={out_err_inc:.4f}"
