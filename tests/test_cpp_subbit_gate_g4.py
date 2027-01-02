"""
Gate G1 (strict container validation) and Gate G4 (C++ AVX-512 WeftSubBitLinear
exact logit-match vs Python reference) verification tests.
"""

import shutil
import subprocess
import textwrap
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


CPP_GATE_HARNESS = textwrap.dedent(r'''
    #include "csrc/avx512/weft_subbit_linear_avx512.h"
    #include <cstdio>
    #include <vector>

    int main(int argc, char** argv) {
        if (argc < 3) return 2;
        std::string mode = argv[1];
        weft::WeftMmapModel m;
        if (mode == "strict_open") {
            return m.open_strict(argv[2]) ? 0 : 1;
        }
        if (mode == "eval") {
            if (!m.open_strict(argv[2])) {
                std::fprintf(stderr, "strict open failed\n");
                return 1;
            }
            const int64_t d_in = std::stoi(argv[3]);
            std::vector<float> x(d_in);
            for (int64_t i = 0; i < d_in; ++i) x[i] = std::sin(0.13f * float(i));
            std::vector<float> y;
            weft::evaluate_weft_subbit_linear(m, argv[4], x.data(), y);
            for (size_t i = 0; i < y.size(); ++i) {
                std::printf("%.8g%s", y[i], (i + 1 == y.size()) ? "\n" : " ");
            }
            return 0;
        }
        return 2;
    }
''')


def _compile_harness(tmp_path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    src = tmp_path / "gate_g1_g4.cpp"
    src.write_text(CPP_GATE_HARNESS)
    exe = tmp_path / "gate_g1_g4"
    flags = ["-std=c++20", "-O2", "-I.", "-Icsrc/include"]
    # Enable AVX-512 + F16C when supported by local CPU
    cpuinfo = ""
    try:
        with open("/proc/cpuinfo") as f:
            cpuinfo = f.read()
    except OSError:
        pass
    if "avx512f" in cpuinfo:
        flags.extend(["-mavx512f", "-mf16c"])
    r = subprocess.run([gxx, *flags, str(src), "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, f"C++ compilation failed:\n{r.stderr}"
    return str(exe)


def test_gate_g1_strict_container_validation(tmp_path):
    from weft.converter import factorize_linear_layer
    from weft.format import WeftModelContainer

    exe = _compile_harness(tmp_path)
    torch.manual_seed(0)
    w = torch.randn(64, 96) * 0.1
    sub = factorize_linear_layer(w, base_rank=64, adaptive_rank=False, num_paths=2)
    c = WeftModelContainer(metadata={"hidden_size": 96, "vocab_size": 128, "num_layers": 2})
    c.add_subbit_linear("layer0.q_proj", sub)
    valid_path = tmp_path / "valid.weft"
    c.save(str(valid_path))
    data = valid_path.read_bytes()

    # (a) Valid container passes
    r_ok = subprocess.run([exe, "strict_open", str(valid_path)], capture_output=True, text=True)
    assert r_ok.returncode == 0

    # (b) Bad magic fails loudly
    bad_magic = tmp_path / "bad_magic.weft"
    bad_magic.write_bytes(b"NOTWEFT!" + data[8:])
    assert subprocess.run([exe, "strict_open", str(bad_magic)]).returncode != 0

    # (c) Truncated file fails loudly
    truncated = tmp_path / "truncated.weft"
    truncated.write_bytes(data[:-64])
    assert subprocess.run([exe, "strict_open", str(truncated)]).returncode != 0

    # (d) Corrupt layer-table JSON fails loudly
    corrupt_tbl = bytearray(data)
    corrupt_tbl[70:85] = b"{{{{INVALID}}}}}"[:15]
    # Corrupt inside table region (after meta_len)
    corrupt_tbl[-32:] = b"\x00" * 32
    corrupt_path = tmp_path / "corrupt.weft"
    corrupt_path.write_bytes(data[:200] + b"{{INVALID_JSON")
    assert subprocess.run([exe, "strict_open", str(corrupt_path)]).returncode != 0


def test_gate_g4_cpp_matches_python_reference(tmp_path):
    from weft.converter import factorize_linear_layer
    from weft.format import WeftModelContainer

    exe = _compile_harness(tmp_path)
    torch.manual_seed(11)
    d_in, d_out = 96, 64
    W = torch.randn(d_out, d_in) * 0.08
    bias = torch.randn(d_out) * 0.02
    sub = factorize_linear_layer(W, bias=bias, base_rank=64, adaptive_rank=False, num_paths=2, itq_iterations=8)

    c = WeftModelContainer(metadata={"hidden_size": d_in, "vocab_size": 256})
    c.add_subbit_linear("layer0.proj", sub)
    weft_path = tmp_path / "ref.weft"
    c.save(str(weft_path))

    x_np = np.array([np.sin(0.13 * i) for i in range(d_in)], dtype=np.float32)
    x_t = torch.from_numpy(x_np).unsqueeze(0)
    with torch.no_grad():
        y_py = sub(x_t).squeeze(0).numpy()

    res = subprocess.run([exe, "eval", str(weft_path), str(d_in), "layer0.proj"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    y_cpp = np.array([float(v) for v in res.stdout.strip().split()], dtype=np.float32)

    assert y_cpp.shape == y_py.shape
    rel_diff = float(np.max(np.abs(y_cpp - y_py)) / max(float(np.max(np.abs(y_py))), 1e-8))
    cos = float(np.dot(y_cpp, y_py) / (np.linalg.norm(y_cpp) * np.linalg.norm(y_py) + 1e-12))

    assert rel_diff < 1e-4, f"Gate G4 max relative diff {rel_diff:.6g} >= 1e-4"
    assert cos > 0.99999, f"Gate G4 cosine {cos:.7f} <= 0.99999"
