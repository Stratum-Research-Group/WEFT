"""C++ layer loop (csrc/cli/weft_layer_forward.h) vs the Python serve_any dumps, stage by stage.
Run: python3 -m pytest tests/test_layer_forward_cpp.py -q -s     (needs g++, torch, transformers)
"""
import os
import shutil
import subprocess
import sys
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "tests"), os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(_ROOT)

pytest.importorskip("transformers")
if shutil.which("g++") is None:
    pytest.skip("g++ not available", allow_module_level=True)

from test_serve_any_vs_hf import _served_and_reference
from export_layer_bundle import export

IDS = [3, 17, 5, 99, 42, 8, 61]


def _build(tmp_path, flags):
    exe = str(tmp_path / ("dump_" + ("native" if "-march=native" in flags else "scalar")))
    r = subprocess.run(["g++", "-O2", "-std=c++17", *flags, "csrc/cli/weft_layer_dump.cpp", "-o", exe],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return exe


@pytest.mark.parametrize("flags", [[], ["-march=native"]], ids=["scalar", "native"])
@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_cpp_matches_python_stages(kind, flags, tmp_path):
    served, _ = _served_and_reference(kind, tmp_path)
    bundle = str(tmp_path / f"{kind}.wlb")
    export(served, IDS, bundle)
    exe = _build(tmp_path, flags)
    r = subprocess.run([exe, bundle, "--tol", "1e-3"], capture_output=True, text=True)
    print(f"\n[{kind} {'native' if flags else 'scalar'}]\n" + r.stdout + r.stderr)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RESULT: PASS" in r.stdout


def test_bad_bundle_fails_loudly(tmp_path):
    exe = _build(tmp_path, [])
    p = tmp_path / "bad.wlb"
    p.write_bytes(b"nope\n")
    r = subprocess.run([exe, str(p)], capture_output=True, text=True)
    assert r.returncode != 0 and "FAIL" in r.stderr


@pytest.mark.parametrize("flags", [[], ["-march=native"]], ids=["scalar", "native"])
@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_cpp_reads_weft_container_and_matches(kind, flags, tmp_path):
    """Step 2: weights come from the .weft file via the C++ sub-bit reader, not from the dense bundle."""
    served, _ = _served_and_reference(kind, tmp_path)
    bundle = str(tmp_path / f"{kind}_expect.wlb")
    export(served, IDS, bundle, weights=False)
    exe = _build(tmp_path, flags)
    r = subprocess.run([exe, bundle, "--weft", str(tmp_path / f"{kind}.weft"), "--tol", "1e-3"], capture_output=True, text=True)
    print(f"\n[{kind} weft-direct {'native' if flags else 'scalar'}]\n" + r.stdout + r.stderr)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RESULT: PASS" in r.stdout and "C++ sub-bit reader" in r.stdout


def test_corrupt_weft_fails_loudly(tmp_path):
    served, _ = _served_and_reference("llama", tmp_path)
    bundle = str(tmp_path / "e.wlb")
    export(served, IDS, bundle, weights=False)
    data = bytearray(open(tmp_path / "llama.weft", "rb").read())
    data[-5] ^= 0xFF  # flip payload bits: checksum must catch it
    bad = tmp_path / "bad.weft"; bad.write_bytes(bytes(data))
    exe = _build(tmp_path, [])
    r = subprocess.run([exe, bundle, "--weft", str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "checksum" in r.stderr
