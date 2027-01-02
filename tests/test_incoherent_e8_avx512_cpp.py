import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from weft.e8_polytope import quantize_linear_e8_incoherent


def test_incoherent_e8_cpp_avx512_parity(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    header = repo_root / "csrc" / "avx512" / "incoherent_e8_avx512.h"
    assert header.exists()

    cpp_src = tmp_path / "incoherent_e8_test.cpp"
    cpp_src.write_text(
        f'#include "{header}"\n'
        'extern "C" void run_gemv(const float* x, const float* signs, int block_dim, '
        'const float* pts, const float* bs, const float* sh, const float* sg, '
        'const float* bias, float* y, int out_f, int in_f) {\n'
        '    weft::incoherent_e8_gemv_f32(x, signs, block_dim, pts, bs, sh, sg, bias, y, out_f, in_f);\n'
        '}\n'
    )
    so_path = tmp_path / "libincoh_e8.so"
    res = subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "-march=native", str(cpp_src), "-o", str(so_path)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.skip(f"g++ -march=native unavailable: {res.stderr}")

    lib = ctypes.CDLL(str(so_path))
    lib.run_gemv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
    ]

    torch.manual_seed(11)
    in_f, out_f = 64, 16
    W = torch.randn(out_f, in_f)
    b = torch.randn(out_f)
    layer = quantize_linear_e8_incoherent(W, bias=b, seed=3)
    x = torch.randn(in_f)

    with torch.no_grad():
        ref = layer(x.unsqueeze(0)).squeeze(0).numpy()

    signs = np.ascontiguousarray(layer.signs_in.detach().numpy(), dtype=np.float32)
    pts = np.ascontiguousarray(layer.base_e8.e8_points.detach().numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(layer.base_e8.block_scale.detach().numpy(), dtype=np.float32)
    sh = np.ascontiguousarray(layer.base_e8.scale_h.detach().numpy(), dtype=np.float32)
    sg = np.ascontiguousarray(layer.base_e8.scale_g.detach().numpy(), dtype=np.float32)
    bias_np = np.ascontiguousarray(layer.base_e8.bias.detach().numpy(), dtype=np.float32)
    x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    y_np = np.zeros(out_f, dtype=np.float32)

    lib.run_gemv(
        x_np.ctypes.data, signs.ctypes.data, int(layer.block_dim),
        pts.ctypes.data, bs.ctypes.data, sh.ctypes.data, sg.ctypes.data,
        bias_np.ctypes.data, y_np.ctypes.data, out_f, in_f,
    )
    np.testing.assert_allclose(y_np, ref, atol=1e-4, rtol=1e-4)


def test_incoherent_e8_forward_smoothquant_cpp_parity():
    from weft.e8_polytope import quantize_linear_e8_ldlq

    torch.manual_seed(5)
    W = torch.randn(16, 64)
    X = torch.randn(32, 64)
    X[:, :8] *= 10.0
    layer = quantize_linear_e8_ldlq(W, X, seed=2, use_smoothquant=True)
    x1 = torch.randn(1, 64)
    with torch.no_grad():
        y_cpp = layer(x1)
        y_ref = torch.nn.functional.linear(x1, layer.reconstruct_weight(), layer.base_e8.bias)
    torch.testing.assert_close(y_cpp, y_ref, atol=1e-4, rtol=1e-4)


def test_incoherent_e8_2shell_cpp_parity():
    from weft.e8_polytope import quantize_linear_e8_incoherent

    torch.manual_seed(9)
    W = torch.randn(16, 64)
    layer = quantize_linear_e8_incoherent(W, seed=1, num_shells=2)
    x1 = torch.randn(1, 64)
    with torch.no_grad():
        y_fwd = layer(x1)
        y_ref = torch.nn.functional.linear(x1, layer.reconstruct_weight(), layer.base_e8.bias)
    torch.testing.assert_close(y_fwd, y_ref, atol=1e-4, rtol=1e-4)
