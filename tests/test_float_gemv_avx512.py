"""O15: the AVX-512 GEMV must match the container's maths.

The container's forward (weft/format.py WeftSubBitLinear.forward) multiplies
FLOAT activations against bipolar {-1,+1} weights unpacked from packed
bitboards (bit 1 -> +1.0, bit 0 -> -1.0; within each 32-bit word bit j is
column j, LSB first). The pre-existing subbit_gemv_avx512_forward takes BOTH
operands as packed bitboards and computes a binary XNOR popcount, which is a
different operation that cannot evaluate the container's product. This test
checks the container-semantics kernel subbit_gemv_avx512_float_forward
(bound as subbit_gemv_avx512_float) against a numpy reference built with the
same unpacking convention as weft/format.py.
"""
import numpy as np
import pytest
import torch


def _pack_bipolar(bits: np.ndarray) -> np.ndarray:
    """Pack a {0,1} bit matrix into uint64 words, format.py convention:
    32-bit words with bit j = column j (LSB first), little-endian pairs."""
    rows, cols = bits.shape
    w32 = np.zeros((rows, cols // 32), dtype=np.uint32)
    for w in range(cols // 32):
        acc = np.zeros(rows, dtype=np.uint64)
        for t in range(32):
            acc |= bits[:, 32 * w + t].astype(np.uint64) << np.uint64(t)
        w32[:, w] = acc.astype(np.uint32)
    return np.ascontiguousarray(
        w32.reshape(rows, cols // 64, 2).view(np.uint64).reshape(rows, cols // 64)
    )


def _load_extension():
    from torch.utils.cpp_extension import load
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent / "csrc" / "avx512" / "subbit_avx512_gemv.cpp"
    import tempfile, os
    build_dir = tempfile.mkdtemp(prefix="weft_avx512_float_")
    return load(
        name="weft_avx512_float_test",
        sources=[str(src)],
        build_directory=build_dir,
        extra_cflags=["-std=c++20", "-O2", "-mavx512f", "-mavx512dq", "-mavx512bw",
                      "-mavx512vl", "-mavx512vpopcntdq", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )


def _cpu_has_avx512_vpopcntdq() -> bool:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            flags = set()
            for line in f:
                if line.startswith("flags"):
                    flags.update(line.split(":", 1)[1].split())
                    break
        required = {"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vpopcntdq"}
        return required.issubset(flags)
    except OSError:
        return False


@pytest.fixture(scope="module")
def ext():
    if not _cpu_has_avx512_vpopcntdq():
        pytest.skip("CPU lacks AVX-512 VPOPCNTDQ support")
    try:
        return _load_extension()
    except Exception as e:  # no compiler / no ninja / unsupported headers
        pytest.skip(f"AVX-512 extension build unavailable: {e}")


def test_float_gemv_matches_container_semantics(ext):
    if not hasattr(ext, "subbit_gemv_avx512_float"):
        pytest.skip("subbit_gemv_avx512_float not bound")
    rng = np.random.default_rng(0)
    try:
        for rows, cols in [(48, 128), (64, 64), (7, 256)]:
            bits = rng.integers(0, 2, size=(rows, cols)).astype(np.uint64)
            packed = _pack_bipolar(bits)
            bipolar = bits.astype(np.float32) * 2 - 1  # bit 1 -> +1, bit 0 -> -1
            x = rng.standard_normal(cols).astype(np.float32)
            scale = 0.5
            ref = (bipolar @ x) * scale
            out = torch.empty(rows, dtype=torch.float32)
            ext.subbit_gemv_avx512_float(
                torch.from_numpy(packed), torch.from_numpy(x), out, scale
            )
            np.testing.assert_allclose(out.numpy(), ref, rtol=1e-4, atol=1e-4)
    except RuntimeError as e:
        if "illegal instruction" in str(e).lower():
            pytest.skip("CPU lacks AVX-512")
        raise
