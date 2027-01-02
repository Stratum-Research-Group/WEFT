"""Step 4: C++ tokenizer (csrc/cli/weft_tokenizer.h, weft_nfc.h, weft_chat_template.h) vs the `tokenizers` library,
NFC vs unicodedata, native server with text in/out.   Run: python3 -m pytest tests/test_tokenizer_cpp.py -q -s
Needs g++, tokenizers, transformers. Real tokenizers (Qwen2.5, Llama 3.2, Gemma 2) are fetched from HuggingFace when reachable;
set WEFT_TOKENIZER_DIRS=dir1:dir2 to test your own tokenizer directories instead."""
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import unicodedata
import urllib.request

import pytest

tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "tests")); sys.path.insert(0, os.path.join(_ROOT, "scripts"))
os.chdir(_ROOT)
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers  # noqa: E402

QWEN_RE = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
TEXTS = ["Hello, world!", "  two  spaces  ", "line1\nline2\r\n\r\n  indented\ttab", "It's we've I'LL don't", "Numbers 1234567 and 3.14159",
         "日本語 and emoji 😀🎉 café naïve", "def f(x):\n    return x**2\n", "<|endoftext|> special", "a" * 40, "   ", "x", "\n", "ΑΒΓ привет",
         "a\u0301 e\u0301 decomposed", "tabs\t\tand   gaps\n\n\nblank"]
CORPUS = ["the quick brown fox jumps over the lazy dog", "hello world, hello there", "def f(x): return x * 2", "numbers 123 456 789",
          "it's we've I'll don't", "line one\nline two\n\nline three", "café naïve résumé", "日本語 text"] * 20


@pytest.fixture(scope="module")
def tok_bin(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tok") / "weft_tok")
    r = subprocess.run(["g++", "-O2", "-std=c++17", "csrc/cli/weft_tok_cli.cpp", "-o", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


def _run(binp, mode, tok, lines):
    r = subprocess.run([binp, mode, tok], input="\n".join(json.dumps(x) for x in lines) + "\n", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [json.loads(l) for l in r.stdout.split("\n") if l]


def _make(kind, d):
    os.makedirs(d, exist_ok=True)
    if kind == "gpt2":
        t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True); t.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    elif kind == "qwenlike":
        t = Tokenizer(models.BPE()); t.normalizer = normalizers.NFC()
        t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(tokenizers.Regex(QWEN_RE), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        t.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    else:  # gemmalike: sentencepiece style with byte fallback
        t = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
        t.normalizer = normalizers.Replace(" ", "\u2581"); t.pre_tokenizer = pre_tokenizers.Split(" ", "merged_with_previous")
        t.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()])
        tr = trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<bos>", "<eos>"])
    t.train_from_iterator(CORPUS, tr)
    p = os.path.join(d, "tokenizer.json"); t.save(p)
    if kind == "gemmalike":  # add the <0xXX> byte tokens as ordinary vocab entries, like real Gemma
        j = json.load(open(p)); v = j["model"]["vocab"]
        for b in range(256):
            v.setdefault("<0x%02X>" % b, len(v))
        json.dump(j, open(p, "w"))
    json.dump({"eos_token": "<|endoftext|>" if kind != "gemmalike" else "<eos>", "bos_token": None if kind != "gemmalike" else "<bos>"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    return Tokenizer.from_file(p), d


@pytest.mark.parametrize("kind", ["gpt2", "qwenlike", "gemmalike"])
def test_trained_tokenizers_match_library(kind, tok_bin, tmp_path):
    ref, d = _make(kind, str(tmp_path / kind))
    got = _run(tok_bin, "encode", d, TEXTS)
    bad = [(t, ref.encode(t, add_special_tokens=False).ids, g) for t, g in zip(TEXTS, got) if ref.encode(t, add_special_tokens=False).ids != g]
    assert not bad, bad[:3]
    ids = [ref.encode(t, add_special_tokens=False).ids for t in TEXTS]
    dec = _run(tok_bin, "decode", d, ids)
    badd = [(t, ref.decode(i), x) for t, i, x in zip(TEXTS, ids, dec) if ref.decode(i) != x]
    assert not badd, badd[:3]


def test_nfc_matches_unicodedata(tmp_path):
    src = tmp_path / "n.cpp"
    src.write_text('#include <iostream>\n#include "weft_tokenizer.h"\nusing namespace weft_tok;\n'
                   'int main(){std::string l;while(std::getline(std::cin,l)){weft_lf::Json j=weft_lf::JsonParser(l.data(),l.size()).parse();Text t(j.s);std::string o;for(uint32_t c:nfc(t.cp))o+=utf8(c);for(unsigned char c:o)std::cout<<(int)c<<" ";std::cout<<"\\n";}}\n')
    exe = str(tmp_path / "n")
    r = subprocess.run(["g++", "-O2", "-std=c++17", "-w", "-Icsrc/cli", str(src), "-o", exe], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-2000:]
    random.seed(1)
    pool = [chr(c) for c in list(range(0x20, 0x250)) + list(range(0x300, 0x370)) + list(range(0x1100, 0x1200)) + list(range(0xAC00, 0xAC40)) + list(range(0x1E00, 0x1F00)) + [0x212B, 0x2126, 0x3099, 0x1D15E, 0x1D165]]
    strs = ["".join(random.choice(pool) for _ in range(random.randint(1, 8))) for _ in range(3000)]
    out = subprocess.run([exe], input="\n".join(json.dumps(s, ensure_ascii=False) for s in strs) + "\n", capture_output=True, text=True).stdout.split("\n")
    for s, o in zip(strs, out):
        assert list(map(int, o.split())) == list(unicodedata.normalize("NFC", s).encode()), repr(s)


def _real_dirs():
    env = os.environ.get("WEFT_TOKENIZER_DIRS")
    if env:
        return env.split(":")
    cache = os.path.expanduser("~/.cache/weft_tok_tests/qwen25"); os.makedirs(cache, exist_ok=True)
    try:
        for f in ("tokenizer.json", "tokenizer_config.json"):
            p = os.path.join(cache, f)
            if not os.path.exists(p):
                urllib.request.urlretrieve("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/" + f, p)
        return [cache]
    except Exception:
        return []


def test_real_tokenizers_parity_with_huggingface(tok_bin):
    dirs = _real_dirs()
    if not dirs:
        pytest.skip("no network and WEFT_TOKENIZER_DIRS not set")
    for d in dirs:
        r = subprocess.run([sys.executable, "scripts/check_tokenizer_parity.py", d, "--bin", tok_bin], capture_output=True, text=True)
        print(f"\n[{d}]\n" + r.stdout + r.stderr[-500:])
        assert r.returncode == 0, r.stdout + r.stderr


def test_unsupported_tokenizer_fails_loudly(tok_bin, tmp_path):
    d = tmp_path / "wp"; d.mkdir()
    (d / "tokenizer.json").write_text(json.dumps({"added_tokens": [], "normalizer": None, "pre_tokenizer": None, "post_processor": None, "decoder": None,
                                                   "model": {"type": "WordPiece", "vocab": {}}}))
    r = subprocess.run([tok_bin, "encode", str(d)], input='"x"\n', capture_output=True, text=True)
    assert r.returncode != 0 and "unsupported" in r.stderr


# ---- server: text in, text out ----
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def test_server_text_and_chat(tmp_path):
    import time, urllib.error
    import torch, transformers
    from weft.converter import convert_model_to_weft
    from weft.serve_any import UniversalSubBitModel
    ref, d = _make("qwenlike", str(tmp_path / "tk"))
    vocab = ref.get_vocab_size()
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=False)
    hf = transformers.LlamaForCausalLM(cfg).eval()
    path = str(tmp_path / "m.weft")
    convert_model_to_weft({k: v.detach().clone() for k, v in hf.state_dict().items()}, cfg.to_dict(), path, base_rank=32, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    srv = str(tmp_path / "srv")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
                        "csrc/cli/weft_server.cpp", "-o", srv], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    port = _free_port()
    p = subprocess.Popen([srv, path, str(port)], env={**os.environ, "WEFT_NATIVE": "1", "WEFT_TOKENIZER": d}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
            except OSError:
                assert p.poll() is None, p.stdout.read()
                time.sleep(0.1)

        _opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def post(route, payload):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            try:
                with _opener.open(req, timeout=60) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        text = "hello world, it's 2026"
        code, body = post("/v1/completions", {"prompt": text, "max_tokens": 6, "ignore_eos": True})
        assert code == 200, body
        ids = ref.encode(text, add_special_tokens=True).ids
        want = served.generate(torch.tensor([ids]), max_new_tokens=6)[0, len(ids):].tolist()
        assert body["choices"][0]["token_ids"] == want
        assert body["choices"][0]["text"] == ref.decode(want)  # incl. U+FFFD for partial byte tokens (lossy, same as the library)
        print("\nserver text:", body["choices"][0]["text"][:60], body["timing"])
        code, body = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})
        assert code == 500 and "chat_template" in body["error"]  # this toy tokenizer has no recognised chat template: loud, not guessed

        # Verify SSE streaming ("stream": True) and worker_pool concurrent requests
        sreq = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps({"prompt": text, "max_tokens": 4, "ignore_eos": True, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with _opener.open(sreq, timeout=60) as sresp:
            sse_raw = sresp.read().decode("utf-8")
        assert "data: [DONE]" in sse_raw and "text_completion" in sse_raw

        from concurrent.futures import ThreadPoolExecutor

        def _hit(i: int):
            if i % 2 == 0:
                with _opener.open(f"http://127.0.0.1:{port}/health", timeout=30) as r:
                    return r.status, json.loads(r.read())["status"] == "healthy"
            c, b = post("/v1/completions", {"prompt": text, "max_tokens": 4, "ignore_eos": True})
            return c, b["choices"][0]["token_ids"] == want[:4]

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_hit, range(6)))
        assert all(c == 200 and ok for c, ok in results), results

        # Verify HTTP/1.1 Keep-Alive connection reuse on /health and /v1/models
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        for route in ("/health", "/v1/models", "/health"):
            conn.request("GET", route, headers={"Connection": "keep-alive"})
            r = conn.getresponse()
            data = json.loads(r.read())
            assert r.status == 200 and data
            assert r.getheader("Connection", "").lower() == "keep-alive"
        conn.close()
        # Verify graceful SIGTERM shutdown exits cleanly (rc == 0)
        p.terminate()
        assert p.wait(timeout=5) == 0
    finally:
        p.kill()


_STEP9 = {"phi3": "microsoft/Phi-3-mini-4k-instruct", "mistral": "unsloth/mistral-7b-instruct-v0.3"}


def _fetch(name):
    cache = os.path.expanduser(f"~/.cache/weft_tok_tests/{name}"); os.makedirs(cache, exist_ok=True)
    try:
        for f in ("tokenizer.json", "tokenizer_config.json"):
            p = os.path.join(cache, f)
            if not os.path.exists(p):
                urllib.request.urlretrieve(f"https://huggingface.co/{_STEP9[name]}/resolve/main/{f}", p)
        return cache
    except Exception:
        return None


@pytest.mark.parametrize("name", ["phi3", "mistral"])
def test_step9_llama2_style_tokenizers_and_chat(name, tok_bin):
    """Llama-2/SentencePiece-style BPE (Strip decoder, Metaspace/legacy:false, added-token rstrip) + Phi-3 and Mistral v0.3 chat templates,
    including the token ids of the rendered chat. Needs network (cached after the first run); skips offline."""
    d = _fetch(name)
    if d is None:
        pytest.skip("no network")
    r = subprocess.run([sys.executable, "scripts/check_tokenizer_parity.py", d, "--bin", tok_bin], capture_output=True, text=True)
    print(f"\n[{name}]\n" + r.stdout + r.stderr[-300:])
    assert r.returncode == 0 and "chat ids: 5/5 match" in r.stdout, r.stdout + r.stderr


def test_step9_mistral_rejects_tools_and_bad_roles(tok_bin):
    d = _fetch("mistral")
    if d is None:
        pytest.skip("no network")
    bad = [[{"role": "assistant", "content": "x"}], [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
           [{"role": "user", "content": "a"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}]]
    for m in bad:
        r = subprocess.run([tok_bin, "chat", d], input=json.dumps(m) + "\n", capture_output=True, text=True)
        assert r.returncode != 0 and "FAIL" in r.stderr, (m, r.stdout, r.stderr)


def test_gemma4_chat_template_cpp_and_python_parity(tok_bin, tmp_path):
    """Verifies C++ weft_chat_template.h (including chat_template.jinja loading) and weft/chat_template.py
    match on Gemma 4 canonical chat formatting (<|turn>...<turn|>), plus real Gemma 4 tokenizer parity when cached."""
    from weft.chat_template import detect_chat_family, render_builtin_chat_template

    ref, d = _make("gemmalike", str(tmp_path / "gemma4_tok"))
    jinja_src = "{# Google Gemma 4 Canonical Chat Template #}\n<|turn>user\n...<turn|>\n<|turn>model\n"
    (tmp_path / "gemma4_tok" / "chat_template.jinja").write_text(jinja_src, encoding="utf-8")
    assert detect_chat_family(jinja_src) == "gemma4"

    chats = [
        [{"role": "user", "content": "What is the capital of France?"}],
        [
            {"role": "system", "content": " Be concise. "},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<|channel>thought\nstep 1<channel|>Hello!"},
            {"role": "user", "content": "2+2?"},
        ],
    ]
    cpp_rendered = _run(tok_bin, "chat", d, chats)
    for msgs, cpp_out in zip(chats, cpp_rendered):
        py_out = render_builtin_chat_template(msgs, family="gemma4", bos_token="<bos>", eos_token="<eos>")
        assert cpp_out == py_out

    import glob
    hub_snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots/*")))
    if hub_snaps:
        r = subprocess.run([sys.executable, "scripts/check_tokenizer_parity.py", hub_snaps[-1], "--bin", tok_bin], capture_output=True, text=True)
        assert r.returncode == 0 and "chat ids: 5/5 match" in r.stdout, r.stdout + r.stderr
