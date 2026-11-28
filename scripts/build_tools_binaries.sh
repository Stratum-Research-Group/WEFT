#!/usr/bin/env bash
set -e

BENCH_SRCS=(
  tools/weft_bench_btb_extravasation.cpp
  tools/weft_bench_meningeal_lymphatics.cpp
  tools/weft_bench_mitochondrial_dynamics.cpp
  tools/weft_bench_neurovascular_coupling.cpp
  tools/weft_bench_opc_differentiation.cpp
  tools/weft_bench_pericyte_no_reflow.cpp
  tools/weft_bench_shear_stress.cpp
  tools/weft_bench_thalamocortical_so_pac.cpp
)

for src in "${BENCH_SRCS[@]}"; do
  bin="${src%.cpp}"
  echo "Compiling $src -> $bin"
  g++ -O3 -march=native "$src" -o "$bin" -lm
done

echo "All tool binaries compiled successfully."
