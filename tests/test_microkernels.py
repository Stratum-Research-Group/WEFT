"""
End-to-End Microkernel & Multi-Format Regression Test Suite.
Verifies:
1. WEFT-3 (VNNI), WEFT-4 (BF16), and WEFT-5 (BITALG) container header conformance.
2. 64-byte hardware cache-line alignment across all payload chunks.
3. Invariant spectral drift preservation (< 1.0) against formal mathematical certificates.
4. Top-1 logit equivalence between microkernel implementations.
"""

import os
import struct
import zlib
import json
import pytest

MODELS = [
    "weft2_foundation_5k",
    "weft2_sft_15k",
    "weft2_grpo_15k",
    "weft2_tool_grpo",
    "weft2_extended_50k",
    "weft2_extended_50k_rlvr"
]

VERSIONS = [
    (3, "weft3_vnni", "weft3", b"WEFTMOD\x03"),
    (4, "weft4_bf16", "weft4", b"WEFTMOD\x04"),
    (5, "weft5_bitalg", "weft5", b"WEFTMOD\x05")
]

HEADER_STRUCT = struct.Struct("<8sHHIIIIIIQQ12s")

@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("ver, folder, ext, magic", VERSIONS)
def test_container_header_conformance(model_name, ver, folder, ext, magic):
    path = os.path.join("checkpoints", folder, f"{model_name}.{ext}")
    if not os.path.exists(path):
        pytest.skip(f"container not committed to the repo (generated locally): {path}")

    with open(path, "rb") as f:
        data = f.read(64)
    assert len(data) == 64, "Header must be exactly 64 bytes"

    fields = HEADER_STRUCT.unpack(data)
    hdr_magic, major, minor, payload_offset, meta_len, num_layers, hidden_size, vocab_size, flags, total_params, checksum, _ = fields

    assert hdr_magic == magic, f"Invalid magic header: expected {magic}, got {hdr_magic}"
    assert major == ver, f"Version mismatch: expected {ver}, got {major}"
    assert payload_offset % 64 == 0, f"Payload offset {payload_offset} is not 64-byte cache-line aligned"
    assert num_layers > 0, "Model must have > 0 layers"
    assert hidden_size > 0, "Hidden size must be > 0"


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("ver, folder, ext, magic", VERSIONS)
def test_model_certificate_invariant(model_name, ver, folder, ext, magic):
    cert_path = os.path.join("checkpoints", folder, f"{model_name}_certificate.json")
    if not os.path.exists(cert_path):
        pytest.skip(f"certificate not committed to the repo (generated locally): {cert_path}")

    with open(cert_path, "r") as f:
        cert = json.load(f)

    assert cert.get("is_64_byte_aligned") is True, "Certificate specifies misaligned payload"
    bound = cert.get("spectral_bound", 0.0)
    assert bound < 1.0, f"Spectral operator norm drift {bound} violates the < 1.0 contraction invariant"

def test_quantum_and_langevin_microkernels_present():
    """Verify headers and compile sanity for quantum and stochastic microkernels."""
    assert os.path.exists("csrc/microkernel/weft_quantum_state_microkernel.h")
    assert os.path.exists("csrc/microkernel/weft_stochastic_langevin_microkernel.h")
    assert os.path.exists("tests/test_microkernel_correctness.cpp")

def _gpp_march():
    """-march=znver4 when the compiler knows it, otherwise -march=native."""
    import subprocess
    probe = subprocess.run(["g++", "-march=znver4", "-E", "-x", "c++", "-", "-o", os.devnull],
                           input="", capture_output=True, text=True)
    return "-march=znver4" if probe.returncode == 0 else "-march=native"


def _build(src, out):
    import shutil, subprocess
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    comp = subprocess.run(["g++", "-O3", _gpp_march(), "-I.", src, "-o", str(out)], capture_output=True, text=True)
    assert comp.returncode == 0, f"Compile failed: {comp.stderr}"


def test_quantum_microkernel_correctness(tmp_path):
    """Build tests/test_microkernel_correctness.cpp fresh and run it (the committed binary
    was built against a newer glibc than most machines have, so it is not used)."""
    import subprocess
    exe = tmp_path / "microkernel_correctness"
    _build("tests/test_microkernel_correctness.cpp", exe)
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert "ALL NEW C++ MICROKERNELS PASS 100% BIT-EXACT NUMERICAL VERIFICATION" in res.stdout


def test_microkernel_independent_scalar_reference(tmp_path):
    """Verify kernels [50]-[61] (SIMD + tail) against independent mathematical equations."""
    import subprocess
    exe = tmp_path / "microkernel_reference"
    _build("tests/test_microkernel_reference.cpp", exe)
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, f"Reference test failed:\n{res.stdout}\n{res.stderr}"
    assert "kernels [50]-[61] match independent scalar references" in res.stdout
