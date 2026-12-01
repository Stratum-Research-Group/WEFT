"""O11B step 13 support boundary: Qwen2/Qwen3 sliding-window config handling in weft-server (WEFT_NATIVE=1).
(1) A real Qwen2.5-style config (use_sliding_window=false but sliding_window and max_window_layers present, no layer_types) must run as full attention, equal to HF.
(2) use_sliding_window=true (the per-layer max_window_layers rule) is not implemented and must be refused loudly, for qwen2 and qwen3, with or without layer_types.
Run: python3 -m pytest tests/test_qwen_window_boundary_o11b.py -q -s"""
import json, os, shutil, socket, subprocess, time, urllib.request
import pytest
torch = pytest.importorskip("torch"); transformers = pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel

_KW = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
           max_position_embeddings=64, tie_word_embeddings=False, attn_implementation="eager")


@pytest.fixture(scope="module")
def binp(tmp_path_factory):
    b = str(tmp_path_factory.mktemp("qw") / "srv")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
                        "csrc/cli/weft_server.cpp", "-o", b], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return b


def _greedy(m, ids, n):
    out = list(ids)
    with torch.no_grad():
        for _ in range(n): out.append(int(m(torch.tensor([out])).logits[0, -1].argmax()))
    return out[len(ids):]


def test_qwen2_flag_false_with_window_fields_runs_full_attention(binp, tmp_path):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(use_sliding_window=False, sliding_window=2, max_window_layers=1, **_KW)
    hf = transformers.Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "norm" in n: p.add_(0.3 * torch.randn_like(p))
            elif "bias" in n: p.copy_(torch.randn_like(p))
            if "embed_tokens" in n: p.mul_(40.0)
            if ("q_proj" in n or "k_proj" in n) and n.endswith("weight"): p.mul_(12.0)  # sharpen attention so a window would visibly change the output
    d = cfg.to_dict(); d.pop("layer_types", None); d["sliding_window"] = 2; d["use_sliding_window"] = False; d["max_window_layers"] = 1  # as in a real Qwen2.5 config.json
    path = str(tmp_path / "q.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items()}, d, path, base_rank=32, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    ref = transformers.Qwen2ForCausalLM(cfg).eval(); ref.load_state_dict(hf.state_dict())
    with torch.no_grad():
        for name, p in ref.named_parameters():
            layer = served.get_layer(name)
            if layer is not None: p.copy_((layer(torch.eye(layer.in_features)) - layer(torch.zeros(1, layer.in_features))).t())  # layer(x) includes the bias
            elif served.get_dense(name) is not None: p.copy_(served.get_dense(name))
            elif name.endswith(".bias") and served.get_layer(name[:-5] + ".weight") is not None:  # biases are stored fp16 in the container
                p.copy_(served.get_layer(name[:-5] + ".weight").bias.detach().float())
    ids = [3, 17, 5, 99, 42, 8, 61, 7, 12]
    want = _greedy(ref, ids, 14)
    alt = transformers.Qwen2Config(use_sliding_window=True, sliding_window=2, max_window_layers=1, **_KW)  # what silently applying the window would compute
    other = transformers.Qwen2ForCausalLM(alt).eval(); other.load_state_dict(ref.state_dict())
    seq = torch.tensor([ids + want])
    with torch.no_grad(): delta = (other(seq).logits - ref(seq).logits).abs().max().item()
    print("window delta", delta, "logit scale", ref(seq).logits.abs().max().item())
    assert delta > 1e-2 and _greedy(other, ids, 14) != want, "window would not change the reference: test proves nothing"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([binp, path, str(port)], env={**os.environ, "WEFT_NATIVE": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try: socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
            except OSError:
                assert p.poll() is None, p.stdout.read(); time.sleep(0.1)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps({"prompt_ids": ids, "max_tokens": 14, "ignore_eos": True}).encode())
        got = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["token_ids"]
        assert got == want
    finally:
        p.kill()


@pytest.mark.parametrize("kind,with_layer_types", [("qwen2", False), ("qwen2", True), ("qwen3", False), ("qwen3", True)])
def test_use_sliding_window_true_is_refused(kind, with_layer_types, binp, tmp_path):
    torch.manual_seed(0)
    C, M = (transformers.Qwen2Config, transformers.Qwen2ForCausalLM) if kind == "qwen2" else (transformers.Qwen3Config, transformers.Qwen3ForCausalLM)
    extra = dict(head_dim=16) if kind == "qwen3" else {}
    cfg = C(use_sliding_window=True, sliding_window=4, max_window_layers=1, **_KW, **extra)
    hf = M(cfg).eval()
    d = cfg.to_dict()
    if not with_layer_types: d.pop("layer_types", None)
    else: assert "sliding_attention" in d["layer_types"]
    path = str(tmp_path / "q.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items()}, d, path, base_rank=32, adaptive_rank=False)
    r = subprocess.run([binp, path, "0"], env={**os.environ, "WEFT_NATIVE": "1"}, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "use_sliding_window" in r.stderr, (r.returncode, r.stderr[-300:])
