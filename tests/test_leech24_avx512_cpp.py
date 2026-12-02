import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from weft.converter import convert_model_to_weft
from weft.format import WeftModelContainer
from weft.leech_polytope import Leech24PolytopeLinear, quantize_linear_leech24


def test_leech24_container_roundtrip(tmp_path):
    torch.manual_seed(123)
    W = torch.randn(16, 48)
    b = torch.randn(16)
    layer = quantize_linear_leech24(W, bias=b)

    c = WeftModelContainer()
    c.add_leech24_linear("fc", layer)
    out_file = tmp_path / "leech24.weft"
    c.save(str(out_file))

    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["fc"].get("kind") == "leech24_polytope"
    restored = loaded.get_leech24_linear("fc")
    assert isinstance(restored, Leech24PolytopeLinear)
    assert isinstance(loaded.get_e8_linear("fc"), Leech24PolytopeLinear)

    x = torch.randn(3, 48)
    torch.testing.assert_close(layer(x), restored(x), atol=5e-3, rtol=5e-3)


def test_leech24_container_pack_int4_roundtrip(tmp_path):
    torch.manual_seed(99)
    W = torch.randn(8, 48)
    b = torch.randn(8)
    layer = quantize_linear_leech24(W, bias=b)

    c = WeftModelContainer()
    c.add_leech24_linear("fc_p4", layer, pack_int4=True)
    out_file = tmp_path / "leech24_p4.weft"
    c.save(str(out_file))

    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["fc_p4"].get("packed_int4") is True
    restored = loaded.get_leech24_linear("fc_p4")
    assert isinstance(restored, Leech24PolytopeLinear)
    x = torch.randn(2, 48)
    y = restored(x)
    assert y.shape == (2, 8)
    assert torch.isfinite(y).all()


def test_convert_model_leech24(tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(48, 16), nn.ReLU(), nn.Linear(16, 8))
    out_file = tmp_path / "model_leech24.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="leech24")

    loaded = WeftModelContainer.load(str(out_file))
    assert "0" in loaded.e8_layers
    assert loaded.e8_layers["0"].get("kind") == "leech24_polytope"


def test_leech24_cpp_avx512_parity(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    header = repo_root / "csrc" / "avx512" / "leech24_polytope_avx512.h"
    assert header.exists()

    cpp_src = tmp_path / "leech24_test.cpp"
    cpp_src.write_text(
        f'#include "{header}"\n'
        'extern "C" void run_gemv(const float* x, const float* pts, const float* bs, '
        'const float* sh, const float* sg, const float* bias, float* y, int out_f, int in_f) {\n'
        '    weft::leech24_polytope_gemv_f32(x, pts, bs, sh, sg, bias, y, out_f, in_f);\n'
        '}\n'
    )
    so_path = tmp_path / "libleech24.so"
    res = subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "-march=native", str(cpp_src), "-o", str(so_path)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.skip(f"g++ -march=native unavailable: {res.stderr}")

    lib = ctypes.CDLL(str(so_path))
    lib.run_gemv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]

    torch.manual_seed(7)
    in_f, out_f = 48, 16
    W = torch.randn(out_f, in_f)
    b = torch.randn(out_f)
    layer = quantize_linear_leech24(W, bias=b)
    x = torch.randn(in_f)

    with torch.no_grad():
        ref = layer(x.unsqueeze(0)).squeeze(0).numpy()

    pts = np.ascontiguousarray(layer.leech_points.detach().numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(layer.block_scale.detach().numpy(), dtype=np.float32)
    sh = np.ascontiguousarray(layer.scale_h.detach().numpy(), dtype=np.float32)
    sg = np.ascontiguousarray(layer.scale_g.detach().numpy(), dtype=np.float32)
    bias_np = np.ascontiguousarray(layer.bias.detach().numpy(), dtype=np.float32)
    x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    y_np = np.zeros(out_f, dtype=np.float32)

    lib.run_gemv(
        x_np.ctypes.data, pts.ctypes.data, bs.ctypes.data,
        sh.ctypes.data, sg.ctypes.data, bias_np.ctypes.data,
        y_np.ctypes.data, out_f, in_f,
    )
    np.testing.assert_allclose(y_np, ref, atol=1e-4, rtol=1e-4)

    with torch.no_grad():
        y_fwd = layer(x.unsqueeze(0)).squeeze(0).numpy()
    np.testing.assert_allclose(y_fwd, ref, atol=1e-4, rtol=1e-4)
