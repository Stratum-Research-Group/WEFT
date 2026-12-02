import torch

from weft.calibration import refit_polytope_scales_adamw
from weft.e8_polytope import quantize_linear_e8_incoherent, quantize_linear_e8_ldlq


def test_e8_ldlq_reduces_anisotropic_output_mse():
    torch.manual_seed(0)
    W = torch.randn(32, 64)
    X = torch.randn(128, 64)
    X[:, :8] *= 8.0  # strong anisotropic activation channels

    with torch.no_grad():
        y_ref = X @ W.t()
        q_ind = quantize_linear_e8_incoherent(W, seed=1)
        mse_ind = torch.nn.functional.mse_loss(q_ind(X), y_ref).item()

    q_ldlq = quantize_linear_e8_ldlq(W, X, seed=1)
    q_ldlq = refit_polytope_scales_adamw(q_ldlq, W, X, steps=25, lr=2e-2)
    with torch.no_grad():
        mse_ldlq = torch.nn.functional.mse_loss(q_ldlq(X), y_ref).item()

    assert torch.isfinite(q_ldlq(X)).all()
    assert mse_ldlq < mse_ind


def test_convert_model_e8_ldlq_e2e(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(32, 16))
    x_cal = torch.randn(32, 32)
    out_file = tmp_path / "ldlq.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="e8_ldlq", calib_inputs={"0": x_cal})
    loaded = WeftModelContainer.load(str(out_file))
    layer = loaded.get_e8_linear("0")
    assert torch.isfinite(layer(x_cal)).all()


def test_convert_model_e8_ldlq_pack_int4(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(2)
    model = torch.nn.Sequential(torch.nn.Linear(32, 16))
    x_cal = torch.randn(32, 32)
    out_file = tmp_path / "ldlq_p4.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="e8_ldlq", calib_inputs={"0": x_cal}, pack_int4=True)
    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["0"].get("packed_int4") is True
    layer = loaded.get_e8_linear("0")
    assert torch.isfinite(layer(x_cal)).all()


def test_e8_ldlq_smoothquant():
    torch.manual_seed(4)
    W = torch.randn(16, 32)
    X = torch.randn(32, 32)
    X[:, :4] *= 12.0
    q = quantize_linear_e8_ldlq(W, X, seed=1, use_smoothquant=True)
    with torch.no_grad():
        y_ref = X @ W.t()
        y = q(X)
        cos = torch.nn.functional.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0).item()
    assert y.shape == (32, 16)
    assert torch.isfinite(y).all()
    assert cos > 0.95


def test_refit_polytope_scales_adamw_preserves_norm_with_large_bias():
    from weft.calibration import refit_polytope_scales_adamw

    torch.manual_seed(7)
    W = torch.randn(32, 64) * 0.05
    b = torch.linspace(-400.0, 400.0, 32)
    X = torch.randn(96, 64)
    q = quantize_linear_e8_ldlq(W, X, bias=b, pack_int4=True, num_shells=2)
    q_refit = refit_polytope_scales_adamw(q, W, X, steps=20)
    with torch.no_grad():
        ratio = float(torch.norm(q_refit.reconstruct_weight().float()) / torch.norm(W.float()))
    assert 0.5 <= ratio <= 1.5
