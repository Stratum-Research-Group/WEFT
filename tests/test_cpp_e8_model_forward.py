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


@pytest.fixture(scope="module")
def cpp_model_exe(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    tmp_dir = tmp_path_factory.mktemp("cpp_e8_bin")
    src = tmp_dir / "cpp_e8_fwd.cpp"
    src.write_text(CPP_MODEL_HARNESS)
    exe = tmp_dir / "cpp_e8_fwd"
    flags = ["-std=c++20", "-O1", "-I."]
    try:
        if "avx512f" in open("/proc/cpuinfo").read():
            flags.extend(["-mavx512f", "-mf16c"])
    except OSError:
        pass
    r = subprocess.run([gxx, *flags, str(src), "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return str(exe)


def test_cpp_weft_model_loader_runs_e8_packed4_transformer_exact(tmp_path, cpp_model_exe):
    sd, cfg = _build_tiny_llama_state_dict()
    # Save packed int4 2-shell E8 container to exercise both Item 2 and Item 4 in C++!
    weft_path = str(tmp_path / "tiny_e8_cpp.weft")
    convert_model_to_weft(sd, cfg, weft_path, quant_mode="e8")

    py_model = UniversalSubBitModel([weft_path])
    with torch.no_grad():
        py_logits, _ = py_model.forward(torch.tensor([[1, 5, 17, 42, 9]]))
        py_last = py_logits[0, -1, :].numpy()
    res = subprocess.run([cpp_model_exe, weft_path], capture_output=True, text=True, check=True)
    cpp_last = np.fromstring(res.stdout.strip(), sep=" ", dtype=np.float32)
    np.testing.assert_allclose(cpp_last, py_last, atol=1e-2, rtol=1e-2)


def test_cpp_weft_model_loader_runs_e8_1bpw_and_incoherent_zlib_exact(tmp_path, cpp_model_exe):
    sd, cfg = _build_tiny_llama_state_dict()
    for mode, u4 in (("e8_1bpw", False), ("e8_1bpw_ldlq", False), ("e8_1bpw_ldlq", True)):
        weft_path = str(tmp_path / f"tiny_{mode}_u4{int(u4)}_cpp.weft")
        convert_model_to_weft(sd, cfg, weft_path, quant_mode=mode, num_shells=2, u4_scales=u4, compress_entropy=True)
        py_model = UniversalSubBitModel([weft_path])
        with torch.no_grad():
            py_logits, _ = py_model.forward(torch.tensor([[1, 5, 17, 42, 9]]))
            py_last = py_logits[0, -1, :].numpy()
        res = subprocess.run([cpp_model_exe, weft_path], capture_output=True, text=True, check=True)
        cpp_last = np.fromstring(res.stdout.strip(), sep=" ", dtype=np.float32)
        np.testing.assert_allclose(cpp_last, py_last, atol=2e-2, rtol=2e-2)


def test_cpp_weft_model_loader_runs_subbit_zlib_leech24_and_int4_embed_exact(tmp_path, cpp_model_exe):
    sd, cfg = _build_tiny_llama_state_dict()
    for mode, u4 in (("subbit", False), ("leech24_incoherent", False), ("leech24_incoherent", True)):
        weft_path = str(tmp_path / f"tiny_{mode}_u4{int(u4)}_cpp.weft")
        convert_model_to_weft(
            sd,
            cfg,
            weft_path,
            quant_mode=mode,
            num_shells=2 if mode == "leech24_incoherent" else 1,
            pack_int4=True,
            u8_scales=not u4,
            u4_scales=u4,
            quantize_embeddings_int4=True,
            compress_entropy=True,
        )
        py_model = UniversalSubBitModel([weft_path], packed_runtime=True)
        with torch.no_grad():
            py_logits, _ = py_model.forward(torch.tensor([[1, 5, 17, 42, 9]]))
            py_last = py_logits[0, -1, :].numpy()
        res = subprocess.run([cpp_model_exe, weft_path], capture_output=True, text=True, check=True)
        cpp_last = np.fromstring(res.stdout.strip(), sep=" ", dtype=np.float32)
        np.testing.assert_allclose(cpp_last, py_last, atol=2e-2, rtol=2e-2)


def test_cpp_rowpool_multithreaded_512_exact(tmp_path, cpp_model_exe):
    torch.manual_seed(111)
    dim = 512
    sd = {
        "model.embed_tokens.weight": torch.randn(64, dim) * 0.1,
        "model.layers.0.input_layernorm.weight": torch.ones(dim),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(dim),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.layers.0.mlp.up_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.layers.0.mlp.down_proj.weight": torch.randn(dim, dim) * 0.04,
        "model.norm.weight": torch.ones(dim),
        "lm_head.weight": torch.randn(64, dim) * 0.1,
    }
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": dim,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "num_hidden_layers": 1,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    for mode in ("e8_ldlq", "e8_1bpw_ldlq"):
        weft_path = str(tmp_path / f"mt512_{mode}.weft")
        convert_model_to_weft(sd, cfg, weft_path, quant_mode=mode, pack_int4=True, u4_scales=True, compress_entropy=True)
        py_model = UniversalSubBitModel([weft_path], packed_runtime=True, verify_checksum=False)
        with torch.no_grad():
            py_logits, _ = py_model.forward(torch.tensor([[1, 5, 17, 42, 9]]))
            py_last = py_logits[0, -1, :].numpy()
        res = subprocess.run([cpp_model_exe, weft_path], capture_output=True, text=True, check=True)
        cpp_last = np.fromstring(res.stdout.strip(), sep=" ", dtype=np.float32)
        np.testing.assert_allclose(cpp_last, py_last, atol=2e-2, rtol=2e-2)
