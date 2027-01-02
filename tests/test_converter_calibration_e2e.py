import pytest
import torch
import pytest
import torch.nn as nn

from weft.converter import convert_model_to_weft
from weft.format import WeftModelContainer


def test_converter_calibration_e2e(tmp_path):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(32, 16))
    x_calib = torch.randn(64, 32)
    with torch.no_grad():
        y_ref = model[0](x_calib)

    uncalib_path = tmp_path / "uncalib.weft"
    calib_path = tmp_path / "calib.weft"

    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(uncalib_path), base_rank=2)
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(calib_path),
        base_rank=2,
        calib_inputs={"0": x_calib},
    )

    c_uncalib = WeftModelContainer.load(str(uncalib_path))
    c_calib = WeftModelContainer.load(str(calib_path))

    layer_uncalib = c_uncalib.get_subbit_linear("0")
    layer_calib = c_calib.get_subbit_linear("0")

    with torch.no_grad():
        err_uncalib = torch.nn.functional.mse_loss(layer_uncalib(x_calib), y_ref).item()
        err_calib = torch.nn.functional.mse_loss(layer_calib(x_calib), y_ref).item()

    assert err_calib <= err_uncalib + 1e-6


@pytest.mark.parametrize("quant_mode", ["e8", "leech24"])
def test_converter_hessian_calibration_polytope(tmp_path, quant_mode):
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(48, 16))
    x_calib = torch.randn(64, 48)
    x_calib[:, :8] *= 10.0  # skewed channel variance
    out_file = tmp_path / f"calib_{quant_mode}.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(out_file),
        quant_mode=quant_mode,
        calib_inputs={"0": x_calib},
    )
    loaded = WeftModelContainer.load(str(out_file))
    layer = loaded.get_e8_linear("0")
    with torch.no_grad():
        y = layer(x_calib)
    assert y.shape == (64, 16)
    assert torch.isfinite(y).all()


def test_compute_smoothquant_scales():
    from weft.calibration import compute_smoothquant_scales

    W = torch.ones(16, 32)
    X = torch.ones(8, 32)
    X[:, :4] = 100.0
    s = compute_smoothquant_scales(W, X, alpha=0.5)
    assert s.shape == (32,)
    assert s[:4].min() > s[4:].max()
    assert torch.isfinite(s).all()


def test_procrustes_align_activations():
    from weft.calibration import procrustes_align_activations

    torch.manual_seed(0)
    H_q = torch.randn(32, 16)
    q_mat, _ = torch.linalg.qr(torch.randn(16, 16))
    H_ref = 2.5 * (H_q @ q_mat)
    R, alpha = procrustes_align_activations(H_q, H_ref)
    err = torch.nn.functional.mse_loss(alpha * (H_q @ R), H_ref).item()
    assert err < 1e-5


def test_conv1d_keys_transpose(tmp_path):
    from weft.converter import convert_model_to_weft

    torch.manual_seed(0)
    # Conv1D weight shape is (in_features=32, out_features=16)
    state = {"0.weight": torch.randn(32, 16), "0.bias": torch.randn(16)}
    out_file = tmp_path / "conv1d.weft"
    convert_model_to_weft(state, {"arch": "gpt2"}, str(out_file), quant_mode="e8_incoherent", conv1d_keys={"0"})
    loaded = WeftModelContainer.load(str(out_file))
    layer = loaded.get_e8_linear("0")
    x = torch.randn(2, 32)
    y = layer(x)
    assert y.shape == (2, 16)
    assert torch.isfinite(y).all()


def test_convert_hf_model_to_weft_conv1d(tmp_path):
    from transformers.pytorch_utils import Conv1D
    from weft.converter import convert_hf_model_to_weft

    torch.manual_seed(0)
    m = torch.nn.Sequential(Conv1D(16, 32))
    out_file = tmp_path / "hf_conv1d.weft"
    convert_hf_model_to_weft(m, {"arch": "gpt2"}, str(out_file), quant_mode="e8_incoherent")
    loaded = WeftModelContainer.load(str(out_file))
    layer = loaded.get_e8_linear("0")
    x = torch.randn(2, 32)
    assert layer(x).shape == (2, 16)


def test_procrustes_multilayer_drift():
    from weft.calibration import procrustes_align_activations

    torch.manual_seed(3)
    H_ref = torch.randn(32, 24)
    q1, _ = torch.linalg.qr(torch.randn(24, 24))
    q2, _ = torch.linalg.qr(torch.randn(24, 24))
    H_drifted = (H_ref @ q1 @ q2) * 0.4
    R, alpha = procrustes_align_activations(H_drifted, H_ref)
    err = torch.nn.functional.mse_loss(alpha * (H_drifted @ R), H_ref).item()
    assert err < 1e-5


def test_quantize_lm_head_and_num_shells(tmp_path):
    from weft.converter import convert_model_to_weft

    torch.manual_seed(0)
    state = {"lm_head.weight": torch.randn(32, 16), "0.weight": torch.randn(16, 16)}
    out_file = tmp_path / "lm_head_2s.weft"
    convert_model_to_weft(
        state, {"arch": "test"}, str(out_file),
        quant_mode="e8_incoherent", quantize_lm_head=True, num_shells=2,
    )
    loaded = WeftModelContainer.load(str(out_file))
    assert "lm_head" in loaded.e8_layers
    assert loaded.e8_layers["0"].get("num_shells") == 2
