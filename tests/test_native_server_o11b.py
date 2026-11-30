"""Step 3: weft-server with WEFT_NATIVE=1 generates through the C++ layer loop; token ids must equal
serve_any greedy decode on the same .weft file.   Run: python3 -m pytest tests/test_native_server_o11b.py -q -s"""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
import torch

pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "tests"))
from test_serve_any_vs_hf import _served_and_reference  # noqa: E402


@pytest.fixture(scope="module")
def server_bin(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("srv") / "weft_server")
    r = subprocess.run(["g++", "-std=c++20", "-O2", "-march=native", "-fopenmp", "-pthread", "-I.", "-Icsrc/include", "-Icsrc/cli",
                        "-Icsrc/loader", "csrc/cli/weft_server.cpp", "-o", out], cwd=_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def _post(port, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _start(server_bin, weft, env_extra):
    port = _free_port()
    p = subprocess.Popen([server_bin, weft, str(port)], env={**os.environ, **env_extra}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); return p, port
        except OSError:
            if p.poll() is not None:
                break
            time.sleep(0.1)
    p.kill(); raise AssertionError("server did not start: " + (p.stdout.read() if p.stdout else ""))


def test_native_generation_matches_python(server_bin, tmp_path):
    served, _ = _served_and_reference("llama", tmp_path)
    p, port = _start(server_bin, str(tmp_path / "llama.weft"), {"WEFT_NATIVE": "1"})
    try:
        prompt = [3, 17, 5, 99]
        code, body = _post(port, {"prompt_ids": prompt, "max_tokens": 8, "ignore_eos": True})
        assert code == 200, body
        got = body["choices"][0]["token_ids"]
        want = served.generate(torch.tensor([prompt]), max_new_tokens=8)[0, len(prompt):].tolist()
        print("\nnative:", got, "\npython:", want, "\ntiming:", body["timing"])
        assert got == want
        assert _post(port, {"prompt": "hello"})[0] == 501      # no tokenizer yet: honest 501, no fake text
        assert _post(port, {"prompt_ids": [9999]})[0] == 400   # out-of-range id rejected
        assert _post(port, {"prompt_ids": []})[0] == 400
    finally:
        p.kill()


def test_native_bad_model_exits_loudly(server_bin, tmp_path):
    bad = tmp_path / "bad.weft"; bad.write_bytes(b"WEFTMOD\x01" + b"\0" * 100)
    r = subprocess.run([server_bin, str(bad), str(_free_port())], env={**os.environ, "WEFT_NATIVE": "1"}, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "could not be loaded" in r.stderr


def test_without_native_still_501(server_bin, tmp_path):
    served, _ = _served_and_reference("llama", tmp_path)
    env = {k: v for k, v in os.environ.items() if k not in ("WEFT_NATIVE", "WEFT_PY_WORKER")}
    p, port = _start(server_bin, str(tmp_path / "llama.weft"), {})
    try:
        assert _post(port, {"prompt_ids": [1, 2]})[0] == 501
    finally:
        p.kill()
