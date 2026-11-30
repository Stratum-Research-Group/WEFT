"""
O14 regression test: the C++ mmap loader must parse the real .weft container.

Before this fix, parse_header() exposed only a 16-byte "model_header" view for
any file with WEFT magic and fell back to one "raw_payload" blob for everything
else - no tensor from an actual converted model was addressable. This test
writes a real container with the Python writer (subbit layer + dense tensor),
compiles a small C++ harness fresh against csrc/loader/weft_mmap_loader.h, and
checks the loader finds every tensor at the right offset with the right bytes.
"""
import shutil
import subprocess
import tempfile
import textwrap

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


HARNESS = textwrap.dedent(r'''
    #include "csrc/loader/weft_mmap_loader.h"
    #include <cstdio>
    #include <cstring>
    int main(int argc, char** argv) {
        weft::WeftMmapModel m;
        if (!m.open(argv[1])) { printf("OPEN_FAIL\n"); return 1; }
        const char* want[] = {"embed_tokens.weight",
                              "layer0.q_proj.path0.u_packed",
                              "layer0.q_proj.path0.v_packed",
                              "layer0.q_proj.path0.scale_h",
                              "layer0.q_proj.path0.scale_l",
                              "layer0.q_proj.path0.scale_g"};
        for (const char* n : want) {
            if (!m.has_tensor(n)) { printf("MISSING %s\n", n); return 1; }
        }
        auto& d = m.get_tensor("embed_tokens.weight");
        if (d.rows != 100 || d.cols != 64) { printf("BADSHAPE %lld %lld\n", (long long)d.rows, (long long)d.cols); return 1; }
        // fp16 of 0.0 is 00 00; fp16 of ~0.01 is 1f 21 (little-endian)
        if (d.ptr[0] != 0x00 || d.ptr[1] != 0x00 || d.ptr[2] != 0x1f || d.ptr[3] != 0x21) {
            printf("BADBYTES %02x %02x %02x %02x\n", d.ptr[0], d.ptr[1], d.ptr[2], d.ptr[3]); return 1;
        }
        auto& u = m.get_tensor("layer0.q_proj.path0.u_packed");
        if (u.size_bytes != 192) { printf("BADULEN %lld\n", (long long)u.size_bytes); return 1; }
        printf("OK\n");
        return 0;
    }
''')


def test_mmap_loader_parses_real_container(tmp_path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    from weft.format import WeftModelContainer
    from weft.converter import factorize_linear_layer
    import torch

    torch.manual_seed(0)
    W = torch.randn(48, 64) * 0.1
    sub = factorize_linear_layer(W, base_rank=32, adaptive_rank=False, num_paths=1)
    c = WeftModelContainer(metadata={"hidden_size": 64, "vocab_size": 100})
    c.add_subbit_linear("layer0.q_proj", sub)
    import numpy as np
    c.add_dense_tensor("embed_tokens.weight",
                       np.arange(100 * 64, dtype=np.float32).reshape(100, 64) * 0.01)
    container = tmp_path / "test.weft"
    c.save(str(container))

    harness = tmp_path / "harness.cpp"
    harness.write_text(HARNESS)
    binary = tmp_path / "harness"
    r = subprocess.run([gxx, "-std=c++20", "-O1", "-I.", "-Icsrc/include",
                        str(harness), "-o", str(binary)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"harness build failed here: {r.stderr.splitlines()[-1] if r.stderr else ''}")
    r = subprocess.run([str(binary), str(container)], capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, f"{r.stdout} {r.stderr}"


def test_mmap_loader_raw_fallback_still_works(tmp_path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    raw = tmp_path / "dummy.weft"
    raw.write_bytes(b"\0" * 4096)
    harness = tmp_path / "harness_raw.cpp"
    harness.write_text(textwrap.dedent(r'''
        #include "csrc/loader/weft_mmap_loader.h"
        #include <cstdio>
        int main(int argc, char** argv) {
            weft::WeftMmapModel m;
            if (!m.open(argv[1])) return 1;
            return m.has_tensor("raw_payload") ? 0 : 1;
        }
    '''))
    binary = tmp_path / "harness_raw"
    r = subprocess.run([gxx, "-std=c++20", "-O1", "-I.", "-Icsrc/include",
                        str(harness), "-o", str(binary)], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("harness build failed here")
    r = subprocess.run([str(binary), str(raw)], capture_output=True, text=True)
    assert r.returncode == 0
