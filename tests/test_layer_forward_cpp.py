"""C++ layer loop (csrc/cli/weft_layer_forward.h) vs the Python serve_any dumps, stage by stage.
Run: python3 -m pytest tests/test_layer_forward_cpp.py -q -s     (needs g++, torch, transformers)
"""
import os
import shutil
import subprocess
import sys
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "tests"), os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(_ROOT)

pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)

from test_serve_any_vs_hf import _served_and_reference
from export_layer_bundle import export

IDS = [3, 17, 5, 99, 42, 8, 61]


def _build(tmp_path, flags):
    exe = str(tmp_path / ("dump_" + ("native" if "-march=native" in flags else "scalar")))
    r = subprocess.run(["g++", "-O2", "-std=c++17", *flags, "csrc/cli/weft_layer_dump.cpp", "-o", exe],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return exe


@pytest.mark.parametrize("flags", [[], ["-march=native"]], ids=["scalar", "native"])
@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_cpp_matches_python_stages(kind, flags, tmp_path):
    served, _ = _served_and_reference(kind, tmp_path)
    bundle = str(tmp_path / f"{kind}.wlb")
    export(served, IDS, bundle)
    exe = _build(tmp_path, flags)
    r = subprocess.run([exe, bundle, "--tol", "1e-3"], capture_output=True, text=True)
    print(f"\n[{kind} {'native' if flags else 'scalar'}]\n" + r.stdout + r.stderr)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RESULT: PASS" in r.stdout


def test_bad_bundle_fails_loudly(tmp_path):
    exe = _build(tmp_path, [])
    p = tmp_path / "bad.wlb"
    p.write_bytes(b"nope\n")
    r = subprocess.run([exe, str(p)], capture_output=True, text=True)
    assert r.returncode != 0 and "FAIL" in r.stderr


@pytest.mark.parametrize("flags", [[], ["-march=native"]], ids=["scalar", "native"])
@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_cpp_reads_weft_container_and_matches(kind, flags, tmp_path):
    """Step 2: weights come from the .weft file via the C++ sub-bit reader, not from the dense bundle."""
    served, _ = _served_and_reference(kind, tmp_path)
    bundle = str(tmp_path / f"{kind}_expect.wlb")
    export(served, IDS, bundle, weights=False)
    exe = _build(tmp_path, flags)
    r = subprocess.run([exe, bundle, "--weft", str(tmp_path / f"{kind}.weft"), "--tol", "1e-3"], capture_output=True, text=True)
    print(f"\n[{kind} weft-direct {'native' if flags else 'scalar'}]\n" + r.stdout + r.stderr)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RESULT: PASS" in r.stdout and "C++ sub-bit reader" in r.stdout


def test_corrupt_weft_fails_loudly(tmp_path):
    served, _ = _served_and_reference("llama", tmp_path)
    bundle = str(tmp_path / "e.wlb")
    export(served, IDS, bundle, weights=False)
    data = bytearray(open(tmp_path / "llama.weft", "rb").read())
    data[-5] ^= 0xFF  # flip payload bits: checksum must catch it
    bad = tmp_path / "bad.weft"; bad.write_bytes(bytes(data))
    exe = _build(tmp_path, [])
    r = subprocess.run([exe, bundle, "--weft", str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "checksum" in r.stderr


def test_dense_bundle_handles_qkv_bias(tmp_path):
    """Bias fix: the dense bundle exports the bias as its own tensor and DenseLinear applies it (Qwen2 q/k/v bias)."""
    import torch, transformers
    from weft.converter import convert_model_to_weft
    from weft.serve_any import UniversalSubBitModel
    torch.manual_seed(1)
    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=False)
    hf = transformers.Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "bias" in n: p.copy_(torch.randn_like(p))
    path = str(tmp_path / "q2.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items()}, cfg.to_dict(), path, base_rank=32, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    assert served.get_layer("model.layers.0.self_attn.q_proj.weight").bias is not None
    bundle = str(tmp_path / "q2.wlb")
    export(served, IDS, bundle)
    assert "q_proj.bias" in open(bundle, "rb").read(4000).decode("latin1")
    exe = _build(tmp_path, ["-march=native"])
    r = subprocess.run([exe, bundle, "--tol", "1e-3"], capture_output=True, text=True)
    print("\n" + r.stdout + r.stderr)
    assert r.returncode == 0 and "RESULT: PASS" in r.stdout
