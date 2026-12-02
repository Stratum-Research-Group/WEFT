import shutil
import subprocess
import textwrap
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel
from tests.test_serve_any_e8_end_to_end import _build_tiny_llama_state_dict


CPP_MODEL_HARNESS = textwrap.dedent(r'''
    #include "csrc/cli/weft_model_loader.h"
    #include <cstdio>
    #include <vector>

    int main(int argc, char** argv) {
        if (argc < 2) return 2;
        auto lm = weft_lf::load_weft_model(argv[1]);
        std::vector<int> ids = {1, 5, 17, 42, 9};
        weft_lf::KVCache cache;
        auto logits = weft_lf::forward(lm.model, ids, cache);
        int vocab = lm.model.cfg.vocab;
        size_t start = logits.size() - (size_t)vocab;
        for (int i = 0; i < vocab; ++i) {
            std::printf("%.8g%s", logits[start + i], (i + 1 == vocab) ? "\n" : " ");
        }
        return 0;
    }
''')


def test_cpp_weft_model_loader_runs_e8_packed4_transformer_exact(tmp_path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    src = tmp_path / "cpp_e8_fwd.cpp"
    src.write_text(CPP_MODEL_HARNESS)
    exe = tmp_path / "cpp_e8_fwd"
    flags = ["-std=c++20", "-O2", "-I."]
    try:
        if "avx512f" in open("/proc/cpuinfo").read():
            flags.extend(["-mavx512f", "-mf16c"])
    except OSError:
        pass
    r = subprocess.run([gxx, *flags, str(src), "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    sd, cfg = _build_tiny_llama_state_dict()
    # Save packed int4 2-shell E8 container to exercise both Item 2 and Item 4 in C++!
    weft_path = str(tmp_path / "tiny_e8_cpp.weft")
    convert_model_to_weft(sd, cfg, weft_path, quant_mode="e8")

    py_model = UniversalSubBitModel([weft_path])
    with torch.no_grad():
        py_logits, _ = py_model.forward(torch.tensor([[1, 5, 17, 42, 9]]))
        py_last = py_logits[0, -1, :].numpy()

    res = subprocess.run([str(exe), weft_path], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    cpp_last = np.array([float(v) for v in res.stdout.strip().split()], dtype=np.float32)
    assert cpp_last.shape == py_last.shape

    rel_diff = float(np.max(np.abs(cpp_last - py_last)) / max(float(np.max(np.abs(py_last))), 1e-8))
    cos = float(np.dot(cpp_last, py_last) / (np.linalg.norm(cpp_last) * np.linalg.norm(py_last) + 1e-12))
    assert rel_diff < 1e-4, f"C++ E8 forward rel_diff={rel_diff}"
    assert cos > 0.99999, f"C++ E8 forward cos={cos}"
