"""O11B step 5: SSE streaming + temperature/top_p/seed sampling in weft-server (WEFT_NATIVE=1 WEFT_TOKENIZER=dir).
Run: python3 -m pytest tests/test_sampling_stream_o11b.py -q -s
Not covered: a real model, concurrency, and the sampled distribution vs a reference (no cross-language RNG to compare)."""
import json, os, shutil, socket, subprocess, sys, time, urllib.error, urllib.request
import pytest

pytest.importorskip("transformers"); pytest.importorskip("tokenizers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "tests"))
from test_tokenizer_cpp import _make, _free_port  # noqa: E402


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    import torch, transformers
    from weft.converter import convert_model_to_weft
    tmp = tmp_path_factory.mktemp("s5")
    ref, d = _make("qwenlike", str(tmp / "tk"))
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=ref.get_vocab_size(), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=128, rms_norm_eps=1e-5, tie_word_embeddings=False)
    hf = transformers.LlamaForCausalLM(cfg).eval()
    path = str(tmp / "m.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items()}, cfg.to_dict(), path, base_rank=32, adaptive_rank=False)
    binp = str(tmp / "srv")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
                        "csrc/cli/weft_server.cpp", "-o", binp], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    port = _free_port()
    p = subprocess.Popen([binp, path, str(port)], env={**os.environ, "WEFT_NATIVE": "1", "WEFT_TOKENIZER": d}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
        except OSError:
            assert p.poll() is None, p.stdout.read()
            time.sleep(0.1)
    yield port
    p.kill()


def _req(port, route, payload):
    return urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})


def post(port, payload, route="/v1/completions"):
    try:
        with urllib.request.urlopen(_req(port, route, payload), timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def stream(port, payload, route="/v1/completions"):
    with urllib.request.urlopen(_req(port, route, {**payload, "stream": True}), timeout=60) as r:
        assert r.status == 200 and "text/event-stream" in r.headers["Content-Type"]
        raw = r.read().decode("utf-8")  # must be valid UTF-8
    events = [e for e in raw.split("\n\n") if e]
    assert all(e.startswith("data: ") for e in events), raw[:300]
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(e[6:]) for e in events[:-1]]
    return chunks


BASE = {"prompt": "hello world", "max_tokens": 24, "ignore_eos": True}


def test_defaults_are_greedy_and_deterministic(srv):
    a = post(srv, BASE)[1]["choices"][0]["token_ids"]
    assert a == post(srv, {**BASE, "temperature": 0})[1]["choices"][0]["token_ids"]
    assert a == post(srv, {**BASE, "temperature": 1.0, "top_p": 1e-9, "seed": 5})[1]["choices"][0]["token_ids"]  # nucleus of one token = greedy
    assert a == post(srv, {**BASE, "temperature": 1e-4, "seed": 5})[1]["choices"][0]["token_ids"]


def test_seed_repeatable_and_varies(srv):
    p = {**BASE, "temperature": 1.5}
    s1 = post(srv, {**p, "seed": 1})[1]["choices"][0]["token_ids"]
    assert s1 == post(srv, {**p, "seed": 1})[1]["choices"][0]["token_ids"]
    outs = {tuple(post(srv, {**p, "seed": k})[1]["choices"][0]["token_ids"]) for k in range(2, 12)}
    assert len(outs | {tuple(s1)}) > 3
    g = post(srv, BASE)[1]["choices"][0]["token_ids"]
    assert any(list(o) != g for o in outs)


def test_stream_matches_nonstream_text_and_finish(srv):
    for extra in ({}, {"temperature": 1.2, "seed": 3, "top_p": 0.9}):
        body = post(srv, {**BASE, **extra})[1]["choices"][0]
        chunks = stream(srv, {**BASE, **extra})
        text = "".join(c["choices"][0].get("text", "") for c in chunks)
        assert text == body["text"]
        assert "\ufffd" not in text or "\ufffd" in body["text"]
        assert chunks[-1]["choices"][0]["finish_reason"] == body["finish_reason"]
        assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])
        assert len(chunks) > 3  # actually incremental
        print("\nstream chunks:", len(chunks), repr(text[:40]))


def test_stream_chat_shape_and_errors(srv):
    code, body = post(srv, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}, "/v1/chat/completions")
    assert code == 500 and "chat_template" in body["error"]  # toy tokenizer has no template: still loud
    assert post(srv, {**BASE, "temperature": -1})[0] == 400
    assert post(srv, {**BASE, "temperature": 99})[0] == 400
    assert post(srv, {**BASE, "top_p": 0})[0] == 400
    assert post(srv, {**BASE, "top_p": 1.5})[0] == 400


def test_concurrent_requests_match_sequential(srv):
    import concurrent.futures as cf
    reqs = [{"prompt": f"hello world {i}", "max_tokens": 16, "ignore_eos": True, "temperature": 1.0 if i % 2 else 0.0, "seed": i} for i in range(12)]
    seq = [post(srv, r)[1]["choices"][0]["token_ids"] for r in reqs]
    with cf.ThreadPoolExecutor(8) as ex:
        par = list(ex.map(lambda r: post(srv, r)[1]["choices"][0]["token_ids"], reqs))
        par_stream = list(ex.map(lambda r: "".join(c["choices"][0].get("text", "") for c in stream(srv, r)), reqs))
    assert par == seq
    assert par_stream == [post(srv, r)[1]["choices"][0]["text"] for r in reqs]
