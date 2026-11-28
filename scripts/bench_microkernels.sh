#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "  WEFT Automated Microkernel Comprehensive Benchmark Suite (Ryzen 7600X)  "
echo "=========================================================================="

mkdir -p results

echo ">>> 1. Building all microkernel benchmark binaries with -O3 -march=native..."
g++ -O3 -march=native -mavx512f -mavx512vnni -fopenmp -I. benchmarks/bench_avx512_vnni.cpp -o build/bench_vnni
g++ -O3 -march=native -mavx512f -mavx512bf16 -fopenmp -I. benchmarks/bench_avx512_bf16.cpp -o build/bench_bf16
g++ -O3 -march=native -mavx512f -mavx512bitalg -mavx512vpopcntdq -mavx512bw -fopenmp -I. benchmarks/bench_avx512_bitalg.cpp -o build/bench_bitalg
g++ -O3 -march=native -mavx512f -mavx512vnni -mavx512bf16 -mavx512bitalg -mavx512vpopcntdq -mavx512bw -mavx512vl -fopenmp -I. benchmarks/bench_weft_suite_combined_tally.cpp -o build/bench_combined

echo ">>> 2. Executing Unified Combined Tally Benchmark..."
./build/bench_combined > results/weft_microkernel_latest_benchmark.txt

echo ">>> 3. Executing Bit-Exact Model Diagnostics..."
.venv/bin/python scripts/diagnose_cross_version_models.py

echo "=========================================================================="
echo "✅ Automated Microkernel Benchmark Complete!"
echo "Report written to: results/weft_microkernel_latest_benchmark.txt"
echo "=========================================================================="
