#!/usr/bin/env python3
"""
Weft Matrix GEMM Throughput & Kernel Benchmark Harness
Stratum Research Group — Performance & Precision Audit
"""

import time
import torch
import numpy as np

def benchmark_cpu_matmul(m: int = 1024, k: int = 4096, n: int = 1024, iterations: int = 20):
    print(f"--- CPU AVX-512 Matrix Benchmark [{m}x{k}x{n}] ---")
    A = torch.randn(m, k, dtype=torch.float32)
    B = torch.randn(k, n, dtype=torch.float32)
    
    # Warmup
    for _ in range(3):
        C = torch.matmul(A, B)
        
    times = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        C = torch.matmul(A, B)
        times.append(time.perf_counter() - t0)
        
    avg_sec = np.median(times)
    flops = 2.0 * m * k * n
    gflops = (flops / avg_sec) / 1e9
    print(f"Median Execution: {avg_sec*1000:.2f} ms | Throughput: {gflops:.2f} GFLOPS")
    return gflops

def benchmark_ternary_quantization(elements: int = 1024 * 4096):
    print(f"\n--- Ternary {-1, 0, +1} Bitboard Weight Packing Benchmark ---")
    weights = torch.randn(elements, dtype=torch.float32)
    threshold = 0.7 * weights.abs().mean()
    
    t0 = time.perf_counter()
    ternary = torch.zeros_like(weights)
    ternary[weights > threshold] = 1.0
    ternary[weights < -threshold] = -1.0
    elapsed = time.perf_counter() - t0
    
    non_zero = (ternary != 0).float().mean().item() * 100
    print(f"Packed {elements} weights in {elapsed*1000:.2f} ms | Non-zero density: {non_zero:.2f}%")

if __name__ == "__main__":
    benchmark_cpu_matmul()
    benchmark_ternary_quantization()
    print("\n✅ Matrix & Bitboard Benchmark Complete.")
