"""O11B step 7: Gemma2 sliding window + attn/final logit soft-capping in the C++ layer loop, via weft-server (WEFT_NATIVE=1).
Reference: HF Gemma2 with the converted file's effective weights, greedy decode. The test is only meaningful if HF with the window
and caps differs from HF without them, which it asserts. Run: python3 -m pytest tests/test_gemma2_window_softcap_o11b.py -q -s"""
import json, os, shutil, socket, subprocess, sys, time, urllib.request
import pytest
torch = pytest.importorskip("torch"); transformers = pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel


def _cfg(window, cap_a, cap_f):
    return transformers.Gemma2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                                     num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rms_norm_eps=1e-5, sliding_window=window,
                                     attn_logit_softcapping=cap_a, final_logit_softcapping=cap_f, query_pre_attn_scalar=16, attn_implementation="eager")


def _greedy(m, ids, n):
    out = list(ids)
    with torch.no_grad():
        for _ in range(n):
            out.append(int(m(torch.tensor([out])).logits[0, -1].argmax()))
    return out[len(ids):]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_server_matches_hf_gemma2(seed, tmp_path):
    torch.manual_seed(seed)
    cfg = _cfg(4, 2.0, 3.0)
    hf = transformers.Gemma2ForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "norm" in n: p.add_(0.2 * torch.randn_like(p))
            else: p.mul_(2.0)  # larger logits so the caps actually bite
    sd = {k: v.detach().clone() for k, v in hf.state_dict().items() if k != "lm_head.weight"}
    path = str(tmp_path / "g2.weft")
    convert_model_to_weft(sd, cfg.to_dict(), path, base_rank=32, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    ref = transformers.Gemma2ForCausalLM(cfg).eval(); ref.load_state_dict(hf.state_dict())
    with torch.no_grad():
        for name, p in ref.named_parameters():
            layer = served.get_layer(name)
            if layer is not None: p.copy_(layer(torch.eye(layer.in_features)).t())
            elif served.get_dense(name) is not None: p.copy_(served.get_dense(name))
    ids = [3, 17, 5, 99, 42, 8, 61, 7, 12]
    want = _greedy(ref, ids, 14)
    plain = transformers.Gemma2ForCausalLM(_cfg(4096, None, None)).eval(); plain.load_state_dict(ref.state_dict())
    assert _greedy(plain, ids, 14) != want, "window/caps do not change the reference output: test would prove nothing"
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
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps({"prompt_ids": ids, "max_tokens": 14, "ignore_eos": True}).encode())
        got = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["token_ids"]
        print("\nseed", seed, "cpp:", got, "\n     hf :", want)
        assert got == want
    finally:
        p.kill()
