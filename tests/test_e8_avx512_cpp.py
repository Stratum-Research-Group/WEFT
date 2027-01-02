import shutil
import subprocess
import textwrap
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from weft.e8_polytope import nearest_e8, quantize_linear_e8


CPP_HARNESS = textwrap.dedent(r'''
    #include "csrc/avx512/e8_polytope_avx512.h"
    #include <cstdio>
    #include <fstream>
    #include <vector>

    int main(int argc, char** argv) {
        std::string mode = argv[1];
        if (mode == "nearest_e8") {
            std::ifstream in(argv[2], std::ios::binary);
            int32_t N = 0;
            in.read(reinterpret_cast<char*>(&N), 4);
            std::vector<float> x(N * 8), q(N * 8);
            in.read(reinterpret_cast<char*>(x.data()), N * 8 * sizeof(float));
            for (int i = 0; i < N; ++i) {
                weft::nearest_e8_f32(&x[i * 8], &q[i * 8]);
            }
            std::ofstream out(argv[3], std::ios::binary);
            out.write(reinterpret_cast<const char*>(q.data()), N * 8 * sizeof(float));
            return 0;
        }
        if (mode == "forward") {
            std::ifstream in(argv[2], std::ios::binary);
            int32_t d_out = 0, d_in = 0, num_blocks = 0;
            in.read(reinterpret_cast<char*>(&d_out), 4);
            in.read(reinterpret_cast<char*>(&d_in), 4);
            in.read(reinterpret_cast<char*>(&num_blocks), 4);
            std::vector<int8_t> q_int8(d_out * num_blocks * 8);
            std::vector<float> bscale(d_out * num_blocks), sh(d_out), sg(d_in), x(d_in), bias(d_out), y(d_out);
            in.read(reinterpret_cast<char*>(q_int8.data()), q_int8.size());
            in.read(reinterpret_cast<char*>(bscale.data()), bscale.size() * 4);
            in.read(reinterpret_cast<char*>(sh.data()), sh.size() * 4);
            in.read(reinterpret_cast<char*>(sg.data()), sg.size() * 4);
            in.read(reinterpret_cast<char*>(bias.data()), bias.size() * 4);
            in.read(reinterpret_cast<char*>(x.data()), x.size() * 4);
            weft::e8_polytope_linear_forward(
                q_int8.data(), bscale.data(), sh.data(), sg.data(), x.data(), bias.data(),
                d_out, d_in, num_blocks, y.data());
            std::ofstream out(argv[3], std::ios::binary);
            out.write(reinterpret_cast<const char*>(y.data()), y.size() * 4);
            return 0;
        }
        return 2;
    }
''')


def _compile(tmp_path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    src = tmp_path / "e8_harness.cpp"
    src.write_text(CPP_HARNESS)
    exe = tmp_path / "e8_harness"
    flags = ["-std=c++20", "-O2", "-I."]
    try:
        if "avx512f" in open("/proc/cpuinfo").read():
            flags.extend(["-mavx512f", "-mf16c"])
    except OSError:
        pass
    r = subprocess.run([gxx, *flags, str(src), "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return str(exe)


def test_cpp_nearest_e8_and_avx512_linear_match_python(tmp_path):
    exe = _compile(tmp_path)
    torch.manual_seed(7)

    # 1. Exact nearest_e8 decoder test (avoid exact half-tie rounding edge cases with irrational shift)
    x_np = (torch.randn(256, 8) * 1.3 + 0.00123).numpy().astype(np.float32)
    q_py = nearest_e8(torch.from_numpy(x_np)).numpy()

    in_bin = tmp_path / "e8_in.bin"
    out_bin = tmp_path / "e8_out.bin"
    in_bin.write_bytes(np.int32(256).tobytes() + x_np.tobytes())
    r = subprocess.run([exe, "nearest_e8", str(in_bin), str(out_bin)], capture_output=True, text=True)
    assert r.returncode == 0
    q_cpp = np.frombuffer(out_bin.read_bytes(), dtype=np.float32).reshape(256, 8)
    # Every vector achieves identical minimal L2 distance (tie-break could choose equidistant vertex)
    dist_py = np.sum((x_np - q_py) ** 2, axis=-1)
    dist_cpp = np.sum((x_np - q_cpp) ** 2, axis=-1)
    assert np.max(np.abs(dist_py - dist_cpp)) < 1e-5

    # 2. Full E8PolytopeLinear AVX-512 forward pass vs PyTorch
    d_out, d_in = 64, 128
    W = torch.randn(d_out, d_in) * 0.08
    bias = torch.randn(d_out) * 0.03
    layer = quantize_linear_e8(W, bias=bias)
    x_vec = torch.randn(d_in)
    with torch.no_grad():
        y_py = layer(x_vec.unsqueeze(0)).squeeze(0).numpy()

    fwd_in = tmp_path / "fwd_in.bin"
    fwd_out = tmp_path / "fwd_out.bin"
    q_i8 = np.rint(layer.e8_points.numpy() * 2.0).astype(np.int8)
    payload = (
        np.int32(d_out).tobytes()
        + np.int32(d_in).tobytes()
        + np.int32(layer.num_blocks).tobytes()
        + q_i8.tobytes()
        + layer.block_scale.detach().numpy().astype(np.float32).tobytes()
        + layer.scale_h.detach().numpy().astype(np.float32).tobytes()
        + layer.scale_g.detach().numpy().astype(np.float32).tobytes()
        + layer.bias.detach().numpy().astype(np.float32).tobytes()
        + x_vec.numpy().astype(np.float32).tobytes()
    )
    fwd_in.write_bytes(payload)
    r2 = subprocess.run([exe, "forward", str(fwd_in), str(fwd_out)], capture_output=True, text=True)
    assert r2.returncode == 0
    y_cpp = np.frombuffer(fwd_out.read_bytes(), dtype=np.float32)

    rel_diff = float(np.max(np.abs(y_cpp - y_py)) / max(float(np.max(np.abs(y_py))), 1e-8))
    cos = float(np.dot(y_cpp, y_py) / (np.linalg.norm(y_cpp) * np.linalg.norm(y_py) + 1e-12))
    assert rel_diff < 1e-4, f"C++ E8 AVX-512 rel_diff={rel_diff}"
    assert cos > 0.99999, f"C++ E8 AVX-512 cos={cos}"
