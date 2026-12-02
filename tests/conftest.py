import os
import pytest

os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"


def pytest_collection_modifyitems(items):
    slow_tokens = ("test_lean_", "test_frontier_160_suite", "test_hf_subbit_quality", "test_gemm_benchmark")
    for item in items:
        nodeid = item.nodeid
        if any(tok in nodeid for tok in slow_tokens):
            item.add_marker(pytest.mark.slow)
