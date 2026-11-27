import pytest
from benchmarks.benchmark_weft_gemm_throughput import benchmark_cpu_matmul, benchmark_ternary_quantization

def test_benchmark_cpu_matmul():
    # Run smaller test matrix
    gflops = benchmark_cpu_matmul(m=256, k=1024, n=256, iterations=5)
    assert gflops > 50.0, f"Expected > 50 GFLOPS on modern CPU, got {gflops:.2f}"

def test_benchmark_ternary_quantization():
    benchmark_ternary_quantization(elements=1024 * 1024)
