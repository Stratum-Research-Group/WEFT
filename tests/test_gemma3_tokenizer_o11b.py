"""O11B step 14: real Gemma3 tokenizer (262k vocab, tokenizer files only, no weights) and Gemma3 chat template (system text goes into the first user turn)
against HuggingFace. Needs network (cached after the first run, about 34 MB); skips offline.
Run: python3 -m pytest tests/test_gemma3_tokenizer_o11b.py -q -s   (WEFT_GEMMA3_TOKENIZER_DIR=dir to use a local copy)"""
import json, os, subprocess, sys, urllib.request
import pytest
pytest.importorskip("transformers")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _dir():
    env = os.environ.get("WEFT_GEMMA3_TOKENIZER_DIR")
    if env: return env
    cache = os.path.expanduser("~/.cache/weft_tok_tests/gemma3"); os.makedirs(cache, exist_ok=True)
    try:
        for f in ("tokenizer.json", "tokenizer_config.json"):
            p = os.path.join(cache, f)
            if not os.path.exists(p): urllib.request.urlretrieve(f"https://huggingface.co/unsloth/gemma-3-1b-it/resolve/main/{f}", p)
        return cache
    except Exception:
        return None


@pytest.fixture(scope="module")
def tok_bin(tmp_path_factory):
    b = str(tmp_path_factory.mktemp("tk") / "weft_tok")
    r = subprocess.run(["g++", "-O2", "-std=c++17", "csrc/cli/weft_tok_cli.cpp", "-o", b], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return b


def test_gemma3_tokenizer_and_chat_parity(tok_bin):
    d = _dir()
    if d is None: pytest.skip("no network")
    r = subprocess.run([sys.executable, "scripts/check_tokenizer_parity.py", d, "--bin", tok_bin], cwd=_ROOT, capture_output=True, text=True)
    print("\n" + r.stdout + r.stderr[-300:])
    assert r.returncode == 0 and "chat ids: 5/5 match" in r.stdout and "encode: 19/19" in r.stdout, r.stdout + r.stderr


def test_gemma3_chat_rejects_bad_roles(tok_bin):
    d = _dir()
    if d is None: pytest.skip("no network")
    bad = [[{"role": "assistant", "content": "x"}], [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
           [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}], [{"role": "tool", "content": "a"}]]
    for m in bad:
        r = subprocess.run([tok_bin, "chat", d], input=json.dumps(m) + "\n", capture_output=True, text=True)
        assert r.returncode != 0 and "FAIL" in r.stderr, (m, r.stdout, r.stderr)
