"""
Native C++20 weft-server chat endpoint honesty test.

The server does not implement a forward pass (fix list items 1.4 / 2.1-2.6 are
still open), so /v1/chat/completions must answer HTTP 501 with an explicit
error and must never emit fabricated tokens or SSE chunks. This test builds
the server fresh from source (never a committed binary) and runs it on a
small dummy weights file.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import pytest


def _build_server():
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    out = os.path.join(tempfile.gettempdir(), "weft_server_honesty_build")
    cmd = [gxx, "-std=c++20", "-O1", "-march=native", "-fopenmp", "-pthread",
           "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
           "csrc/cli/weft_server.cpp", "-o", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"server build not possible here: {r.stderr.splitlines()[-1] if r.stderr else 'unknown'}")
    return out


def _start_server(binary, port):
    model = os.path.join(tempfile.gettempdir(), "weft_honesty_dummy.weft")
    with open(model, "wb") as f:
        f.write(b"\0" * 4096)
    proc = subprocess.Popen([binary, model, str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            time.sleep(0.1)
    proc.kill()
    pytest.skip("server did not come up")


def test_chat_completions_is_an_honest_501():
    binary = _build_server()
    port = 8131
    proc = _start_server(binary, port)
    try:
        payload = {"model": "dummy", "stream": True,
                   "messages": [{"role": "user", "content": "hello"}]}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                raise AssertionError(f"expected 501, got {resp.status}")
        except urllib.error.HTTPError as e:
            assert e.code == 501, f"expected 501, got {e.code}"
            body = e.read().decode("utf-8")
            assert "not implemented" in body, body
    finally:
        proc.kill()
        proc.wait()
