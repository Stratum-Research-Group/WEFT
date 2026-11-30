"""O11B step 8: q/k-norm path (Qwen3) and sub-bit ranks that are not a multiple of 32, via weft-server (WEFT_NATIVE=1).
Reference: HF with the converted file's effective weights, greedy decode. Run: python3 -m pytest tests/test_qknorm_rank_o11b.py -q -s"""
import json, os, shutil, socket, subprocess, time, urllib.request
import pytest
torch = pytest.importorskip("torch"); transformers = pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel


def _model(kind):
    common = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=16, max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=False, attn_implementation="eager")
    if kind == "qwen3":
        cfg = transformers.Qwen3Config(**common); return cfg, transformers.Qwen3ForCausalLM(cfg).eval()
    cfg = transformers.LlamaConfig(**{k: v for k, v in common.items()}); return cfg, transformers.LlamaForCausalLM(cfg).eval()


def _greedy(m, ids, n):
    out = list(ids)
    with torch.no_grad():
        for _ in range(n): out.append(int(m(torch.tensor([out])).logits[0, -1].argmax()))
    return out[len(ids):]


@pytest.mark.parametrize("kind,rank", [("qwen3", 32), ("qwen3", 20), ("llama", 20), ("llama", 48), ("llama", 7)])
def test_server_matches_hf(kind, rank, tmp_path):
    torch.manual_seed(1)
    cfg, hf = _model(kind)
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "norm" in n: p.add_(0.3 * torch.randn_like(p))
    path = str(tmp_path / "m.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items()}, cfg.to_dict(), path, base_rank=rank, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    ref = type(hf)(cfg).eval(); ref.load_state_dict(hf.state_dict())
    with torch.no_grad():
        for name, p in ref.named_parameters():
            layer = served.get_layer(name)
            if layer is not None: p.copy_(layer(torch.eye(layer.in_features)).t())
            elif served.get_dense(name) is not None: p.copy_(served.get_dense(name))
    if kind == "qwen3":
        assert any("q_norm" in n for n, _ in ref.named_parameters())
    ids = [3, 17, 5, 99, 42, 8]
    want = _greedy(ref, ids, 12)
    binp = str(tmp_path / "srv")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
                        "csrc/cli/weft_server.cpp", "-o", binp], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([binp, path, str(port)], env={**os.environ, "WEFT_NATIVE": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try: socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
            except OSError:
                assert p.poll() is None, p.stdout.read(); time.sleep(0.1)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps({"prompt_ids": ids, "max_tokens": 12, "ignore_eos": True}).encode())
        got = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["token_ids"]
        print(f"\n{kind} rank {rank}: cpp {got}\n               hf  {want}")
        assert got == want
    finally:
        p.kill()


def test_gemma3_is_refused_unless_overridden(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.Gemma2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                    num_key_value_heads=2, head_dim=16, max_position_embeddings=64, query_pre_attn_scalar=16)
    hf = transformers.Gemma2ForCausalLM(cfg).eval()
    d = cfg.to_dict(); d["model_type"] = "gemma3_text"
    path = str(tmp_path / "g3.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items() if k != "lm_head.weight"}, d, path, base_rank=32, adaptive_rank=False)
    binp = str(tmp_path / "srv")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
                        "csrc/cli/weft_server.cpp", "-o", binp], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    env = {k: v for k, v in os.environ.items() if k != "WEFT_ALLOW_UNSUPPORTED"}
    r = subprocess.run([binp, path, "0"], env={**env, "WEFT_NATIVE": "1"}, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "Refusing to load" in r.stderr
    p = subprocess.Popen([binp, path, "18999"], env={**env, "WEFT_NATIVE": "1", "WEFT_ALLOW_UNSUPPORTED": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(2.0)
        assert p.poll() is None, "override should let the server start"
    finally:
        p.kill(); err = p.stderr.read()
    assert "NOT valid" in err
