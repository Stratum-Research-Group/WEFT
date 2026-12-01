"""O11B step 13: Gemma3 text (per-layer local/global rope base, sliding window pattern, q/k-norm, linear rope scaling on global layers) via
weft-server (WEFT_NATIVE=1). Reference: HF Gemma3ForCausalLM with the converted file's effective weights, greedy decode.
Run: python3 -m pytest tests/test_gemma3_text_o11b.py -q -s"""
import copy, json, os, shutil, socket, subprocess, time, urllib.request
import pytest
torch = pytest.importorskip("torch"); transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma3TextConfig") or shutil.which("g++") is None:
    pytest.skip("Gemma3 or g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel


def _cfg(window=4, local=10000.0, glob=1000000.0, scaling=None):
    kw = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
              max_position_embeddings=128, rms_norm_eps=1e-6, sliding_window=window, layer_types=["sliding_attention", "full_attention"] * 3, query_pre_attn_scalar=16, attn_implementation="eager",
              rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": local},
                               "full_attention": {"rope_type": scaling["rope_type"] if scaling else "default", "rope_theta": glob, **({"factor": scaling["factor"]} if scaling else {})}})
    return transformers.Gemma3TextConfig(**kw)


def _greedy(m, ids, n):
    out = list(ids)
    with torch.no_grad():
        for _ in range(n): out.append(int(m(torch.tensor([out])).logits[0, -1].argmax()))
    return out[len(ids):]


@pytest.fixture(scope="module")
def binp(tmp_path_factory):
    b = str(tmp_path_factory.mktemp("g3") / "srv")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
                        "csrc/cli/weft_server.cpp", "-o", b], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return b


_L8 = {"rope_type": "linear", "factor": 8.0}  # what the real gemma-3 4B/12B/27B text configs use


@pytest.mark.parametrize("seed,scaling,legacy", [(0, None, False), (1, None, False), (2, {"rope_type": "linear", "factor": 2.0}, False), (3, _L8, False), (4, _L8, True)])
def test_server_matches_hf_gemma3(seed, scaling, legacy, binp, tmp_path):
    torch.manual_seed(seed)
    cfg = _cfg(scaling=scaling)
    hf = transformers.Gemma3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "norm" in n: p.add_(0.2 * torch.randn_like(p))
            if "q_proj" in n or "k_proj" in n: p.mul_(4.0)  # sharpen attention so rope position scaling changes the argmax, not just tiny logits
    sd = {k: v.detach().clone() for k, v in hf.state_dict().items() if k != "lm_head.weight"}
    path = str(tmp_path / "g3.weft")
    cd = cfg.to_dict()
    if legacy:  # older config.json layout: flat rope_theta / rope_local_base_freq / rope_scaling instead of rope_parameters
        cd.pop("rope_parameters", None); cd["rope_theta"] = 1000000.0; cd["rope_local_base_freq"] = 10000.0; cd["rope_scaling"] = dict(scaling)
        assert "rope_parameters" not in cd
    convert_model_to_weft(sd, cd, path, base_rank=32, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    ref = transformers.Gemma3ForCausalLM(cfg).eval(); ref.load_state_dict(hf.state_dict())
    with torch.no_grad():
        for name, p in ref.named_parameters():
            layer = served.get_layer(name)
            if layer is not None: p.copy_(layer(torch.eye(layer.in_features)).t())
            elif served.get_dense(name) is not None: p.copy_(served.get_dense(name))
    ids = [3, 17, 5, 99, 42, 8, 61, 7, 12]
    want = _greedy(ref, ids, 14)
    # discrimination: the window and the local rope base must matter for the reference
    alts = [_cfg(window=4096, scaling=scaling), _cfg(local=1000000.0, scaling=scaling)] + ([_cfg(scaling=None)] if scaling else [])
    for alt in alts:
        other = transformers.Gemma3ForCausalLM(alt).eval(); other.load_state_dict(ref.state_dict())
        seq = torch.tensor([ids + want])
        with torch.no_grad():
            delta = (other(seq).logits - ref(seq).logits).abs().max().item()
        if alt is alts[-1] and scaling:  # rope scaling must change the greedy tokens themselves, or the token comparison cannot detect a missing scale
            assert _greedy(other, ids, 14) != want, "tokens identical with and without rope scaling: test cannot detect scaling"
        assert delta > 1e-2, f"reference insensitive to window/rope base/scaling (max logit delta {delta:.2e}): test would prove nothing"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([binp, path, str(port)], env={**os.environ, "WEFT_NATIVE": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try: socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
            except OSError:
                assert p.poll() is None, p.stdout.read(); time.sleep(0.1)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps({"prompt_ids": ids, "max_tokens": 14, "ignore_eos": True}).encode())
        got = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["token_ids"]
        print("\nseed", seed, scaling, "\n cpp", got, "\n hf ", want)
        assert got == want
    finally:
        p.kill()


def test_unknown_gemma3_rope_scaling_refused(binp, tmp_path):
    torch.manual_seed(0)
    cfg = _cfg(); hf = transformers.Gemma3ForCausalLM(cfg).eval()
    d = cfg.to_dict(); d["rope_parameters"]["full_attention"]["rope_type"] = "yarn"
    path = str(tmp_path / "y.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items() if k != "lm_head.weight"}, d, path, base_rank=32, adaptive_rank=False)
    r = subprocess.run([binp, path, "0"], env={**os.environ, "WEFT_NATIVE": "1"}, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "yarn" in r.stderr
