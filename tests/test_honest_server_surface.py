"""
Regression test for the fabricated-endpoint sweep (round 2 review, O12/O19).

These endpoints used to return invented content (a 161-adapter catalog naming
unproved conjectures, council deliberations with convergence 1.0, a
"weft-frontier-1.04T-moe" sharded-stream status, a canned adapter blend).
They must stay gone: every one of them must return 404 from a fresh build.
"""
import json
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import pytest

REMOVED_PATHS = [
    ("POST", "/v1/council/deliberate"),
    ("POST", "/v1/council/deliberate_stream"),
    ("POST", "/v1/adapters/blend"),
]

# These two URLs substring-match the real list endpoints ("/v1/adapters",
# "/v1/models"), so after the fabricated branches were removed they answer
# 200 with the honest list. They must never again carry the invented content.
CLEANED_PATHS = [
    ("GET", "/v1/adapters/catalog",
     ["ADAPT-F160", "total_registered", "Riemann", "P vs NP", "Twin Prime"]),
    ("GET", "/v1/models/1t/sharded_stream",
     ["1.04T", "total_shards", "streaming_ready"]),
]


def _build_and_start(port):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    out = tempfile.mktemp(prefix="weft_server_surface_build_")
    cmd = [gxx, "-std=c++20", "-O1", "-march=native", "-fopenmp", "-pthread",
           "-I.", "-Icsrc/include", "-Icsrc/cli", "-Icsrc/loader",
           "csrc/cli/weft_server.cpp", "-o", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("server build not possible here")
    model = tempfile.mktemp(prefix="weft_surface_dummy_", suffix=".weft")
    with open(model, "wb") as f:
        f.write(b"\0" * 4096)
    proc = subprocess.Popen([out, model, str(port)],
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


def test_fabricated_endpoints_are_gone():
    port = 8132
    proc = _build_and_start(port)
    try:
        for method, path in REMOVED_PATHS:
            data = json.dumps({"query": "x", "id": "y"}).encode("utf-8") if method == "POST" else None
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    raise AssertionError(f"{method} {path}: expected 404, got {resp.status}")
            except urllib.error.HTTPError as e:
                assert e.code == 404, f"{method} {path}: expected 404, got {e.code}"
        for method, path, banned in CLEANED_PATHS:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                body = resp.read().decode("utf-8")
            for marker in banned:
                assert marker not in body, f"{method} {path}: fabricated marker {marker!r} still served"
    finally:
        proc.kill()
        proc.wait()
