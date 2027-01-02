#!/usr/bin/env python3
"""
scripts/weft_cmd.py
In-Depth Step-by-Step Whole-Repository Playbook & Runner for Stratum WEFT (`./weft-cmd`).

Covers 12 phases spanning environment setup, C++20/AVX-512 native compilation,
Lean 4 + Mathlib `#print axioms` formal verification, independent scalar ULP microkernel
validation, sub-bit model conversion & evaluation, RLVR training pipelines,
HTTP/SSE + physics microservice serving, test suites, GPU/Triton benchmarks,
monograph reader publishing, the 8-step new-domain engineering recipe, and
air-gapped release packaging.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

PHASES: list[dict[str, str]] = [
    {"num": "01", "slug": "env", "title": "Environment, CPU Features, Lean 4 & Air-Gap Preflight"},
    {"num": "02", "slug": "build", "title": "Native C++20 / AVX-512 Binaries & Rust Studio Build"},
    {"num": "03", "slug": "formal", "title": "Lean 4 & Mathlib Formal Verification + `#print axioms` Audits"},
    {"num": "04", "slug": "microkernels", "title": "AVX-512 Physics Microkernels: Correctness, Scalar Reference & Zen 4 Profiling"},
    {"num": "05", "slug": "models", "title": "Sub-Bit (.weft3/.weft4/.weft5/.weft) Conversion, Inspection & Quantization Drift"},
    {"num": "06", "slug": "train", "title": "Pretraining, Multi-Scale Distillation, SFT/GRPO Alignment & RLVR"},
    {"num": "07", "slug": "serve", "title": "Interactive Chat, FastAPI & Native C++20 Inference + Physics Microservices"},
    {"num": "08", "slug": "test", "title": "Full Pytest, Regression Guardrails & Architecture Verification Tiers"},
    {"num": "09", "slug": "bench", "title": "Speculative Decoding, Triton Kernels & GEMM Throughput Benchmarks"},
    {"num": "10", "slug": "docs", "title": "Manuscript Audits, KaTeX Linting, Offline HTML Reader & Monograph Exports"},
    {"num": "11", "slug": "new-domain", "title": "End-to-End Recipe: Adding a New WEFT Canon Volume/Chapter + Formal + Kernel + API"},
    {"num": "12", "slug": "release", "title": "Vector/BOM Audits, QA Gatekeeper, Checksums & Local Bundle Packaging"},
]

PROTECTED_PHYSICS_MODULES = [
    "formal/HawkingPageCurveIslandInvariants.lean",
    "formal/TraversableWormholeTeleportationInvariants.lean",
    "formal/AdSCFTDictionaryRenormalizationInvariants.lean",
    "formal/RyuTakayanagiMinimalSurfaceInvariants.lean",
    "formal/SYKQuantumChaosSchwarzianInvariants.lean",
    "formal/ChernSimonsKauffmanBracketInvariants.lean",
    "formal/PhononicBandgapTopologicalAcousticsInvariants.lean",
    "formal/CircuitQuantumAcoustodynamicsInvariants.lean",
    "formal/OptomechanicalGroundStateSqueezingInvariants.lean",
    "formal/PhononBlockadeNonClassicalStatesInvariants.lean",
    "formal/QuantumCoherenceWorkExtractionInvariants.lean",
    "formal/NanoscaleLandauerDissipationInvariants.lean",
    "formal/AutonomousQuantumAbsorptionRefrigeratorInvariants.lean",
    "formal/AnomalousThermalRectificationDiodeInvariants.lean",
    "formal/EigenstateThermalizationHypothesisInvariants.lean",
    "formal/ManyBodyLocalizationLBitsInvariants.lean",
    "formal/QuantumManyBodyScarsPXPInvariants.lean",
    "formal/OperatorGrowthKrylovComplexityInvariants.lean",
]

STEPS: list[dict[str, Any]] = [
    # --- Phase 01: env ---
    {
        "id": "01.1",
        "phase": "env",
        "title": "Verify Python (.venv / uv), compiler toolchain, and editable package",
        "safety": "read-only",
        "cmd": ".venv/bin/python --version && uv --version && g++ --version | head -n 1 && python3 -c \"import weft; print(weft.__file__)\"",
        "files": ["pyproject.toml", "uv.lock", "weft/cli.py"],
        "purpose": "Confirm Python 3.12 virtualenv, `uv`, `g++`, and editable `weft` package imports match `pyproject.toml`.",
        "expected": "Python 3.12.x, uv version, GCC supporting `-march=znver4` + `-std=c++20`, and `weft/__init__.py` path inside repo.",
        "pitfalls": "Bare system `python3` lacks `torch`/`transformers`/`pytest`; use `.venv/bin/python` or `uv run` for ML and pytest targets.",
    },
    {
        "id": "01.2",
        "phase": "env",
        "title": "Check host CPU AVX-512 VNNI / BF16 / VPOPCNTDQ / BITALG flags",
        "safety": "read-only",
        "cmd": "uv run python scripts/check_cpu_vnni.py && grep -m1 -oE 'avx512[^ ]*' /proc/cpuinfo | sort -u | tr '\\n' ' '; echo",
        "files": ["scripts/check_cpu_vnni.py"],
        "purpose": "Verify silicon ISA extensions needed by native AVX-512 GEMV and physics microkernels before running `-march=znver4` binaries.",
        "expected": "Presence of `avx512f`, `avx512_vnni`, `avx512_bf16`, `avx512_vpopcntdq`, `avx512_bitalg` on Zen 4 hosts.",
        "pitfalls": "Compiling with `-march=znver4` on older AVX2-only hosts will raise `SIGILL` at runtime; check CPU flags first.",
    },
    {
        "id": "01.3",
        "phase": "env",
        "title": "Verify Lean 4.33.1 toolchain, symlinked Mathlib cache & air-gap remotes",
        "safety": "read-only",
        "cmd": "cat lean-toolchain && lean --version && ls -la .lake/packages/mathlib 2>/dev/null || ls -la .lake/packages && git status --short | head -n 20",
        "files": ["lean-toolchain", "lakefile.lean", "lake-manifest.json"],
        "purpose": "Confirm Lean compiler version matches `lean-toolchain`, `.lake/packages` resolves locally (no network download), and inspect working tree.",
        "expected": "Lean 4.33.1, local `.lake/packages` resolution cleanly intact, clean or known working tree.",
        "pitfalls": "Do NOT run `lake update` or `git push` (workspace operates strictly air-gapped with zero remote network operations).",
    },
    {
        "id": "01.4",
        "phase": "env",
        "title": "Audit filesystem storage & large checkpoint directories",
        "safety": "read-only",
        "cmd": "df -h /home . && git rev-parse HEAD && git branch --show-current",
        "files": ["FLEET_SHARD_INVENTORY.md", ".gitignore"],
        "purpose": "Record baseline HEAD commit, branch, and free disk space before compiling binaries, benchmarks, or standalone artifacts.",
        "expected": "Ample free space (>200 GB on `/home`) and exact 40-char HEAD hash.",
        "pitfalls": "Building PDFs, C++ objects, or Lake build artifacts can consume gigabytes if disk headroom is tight.",
    },

    # --- Phase 02: build ---
    {
        "id": "02.1",
        "phase": "build",
        "title": "Compile Native C++20 HTTP/SSE & Physics Microservice Server (`build/weft-server`)",
        "safety": "build",
        "cmd": "mkdir -p build && g++ -O3 -march=znver4 -std=c++20 -I. -Icsrc -Icsrc/include -Icsrc/engine -Iinclude -lpthread csrc/cli/weft_server.cpp -o build/weft-server",
        "files": ["csrc/cli/weft_server.cpp", "csrc/microkernel/weft_microkernel_specs.h"],
        "purpose": "Build the zero-dependency C++20 `mmap` sub-bit HTTP/SSE inference server exposing chat, adapter hot-swap, and all `/v1/physics/*` routes.",
        "expected": "Exit code 0 producing executable `build/weft-server` with zero compiler errors.",
        "pitfalls": "Always include `-I. -Icsrc -Icsrc/include -Icsrc/engine -Iinclude -lpthread` so microkernel headers and POSIX threads link properly.",
    },
    {
        "id": "02.2",
        "phase": "build",
        "title": "Compile Native C++ CLI (`build/weft-cli`)",
        "safety": "build",
        "cmd": "mkdir -p build && g++ -O3 -march=znver4 -std=c++20 -I. -Icsrc -Icsrc/include -Icsrc/engine -Iinclude csrc/cli/weft_cli.cpp -o build/weft-cli",
        "files": ["csrc/cli/weft_cli.cpp"],
        "purpose": "Compile the standalone zero-copy `mmap` C++ CLI binary used by release gatekeeper layer-throughput checks.",
        "expected": "Exit code 0 producing executable `build/weft-cli`.",
        "pitfalls": "Gatekeeper script `verify_fast_gate.sh` expects `build/weft-cli` whenever `/run/media/akarta/AI/models/gemma-4-E2B-it-subbit.weft` is mounted.",
    },
    {
        "id": "02.3",
        "phase": "build",
        "title": "Compile AVX-512 Microkernel Correctness Test Binary (`tests/test_microkernel_correctness`)",
        "safety": "build",
        "cmd": "g++ -O3 -march=znver4 -I. tests/test_microkernel_correctness.cpp -o tests/test_microkernel_correctness",
        "files": ["tests/test_microkernel_correctness.cpp"],
        "purpose": "Build all 46 invariant & bit-exact property assertions covering quantum, optical, relativistic, condensed-matter, and physics kernels.",
        "expected": "Clean compilation into `tests/test_microkernel_correctness`.",
        "pitfalls": "Uses `-march=znver4` to emit true 512-bit AVX-512 instructions rather than scalar fallbacks.",
    },
    {
        "id": "02.4",
        "phase": "build",
        "title": "Compile Independent Scalar Reference Suite (`tests/test_microkernel_reference`)",
        "safety": "build",
        "cmd": "g++ -O3 -march=znver4 -I. tests/test_microkernel_reference.cpp -o tests/test_microkernel_reference",
        "files": ["tests/test_microkernel_reference.cpp"],
        "purpose": "Build independent mathematical reference tests (`N=21`: 16 SIMD lanes + 5 scalar tail lanes) for kernels `[50]`–`[61]`.",
        "expected": "Clean compilation into `tests/test_microkernel_reference`.",
        "pitfalls": "Tests both vector loop body and odd scalar tail; never skip compiling after editing any `csrc/microkernel/*.h` header.",
    },
    {
        "id": "02.5",
        "phase": "build",
        "title": "Compile CPU-Pinned Median/IQR Cycle Profiler (`benchmarks/bench_microkernel_cycles`)",
        "safety": "build",
        "cmd": "g++ -O3 -march=znver4 -I. benchmarks/bench_microkernel_cycles.cpp -o benchmarks/bench_microkernel_cycles",
        "files": ["benchmarks/bench_microkernel_cycles.cpp"],
        "purpose": "Compile the RDTSC/RDTSCP hardware cycle benchmark across all 61 kernels with Linux `sched_setaffinity` pinning and IQR spread reporting.",
        "expected": "Clean compilation into `benchmarks/bench_microkernel_cycles`.",
        "pitfalls": "Requires Linux `<sched.h>` for core pinning (guarded via `#ifdef __linux__`).",
    },
    {
        "id": "02.6",
        "phase": "build",
        "title": "Compile Biophysical C++ Tools & Typecheck Rust Studio",
        "safety": "build",
        "cmd": "bash scripts/build_tools_binaries.sh && cargo check --manifest-path tools/weft_studio/Cargo.toml",
        "files": ["scripts/build_tools_binaries.sh", "tools/weft_studio/Cargo.toml"],
        "purpose": "Build the `tools/weft_bench_*` C++ biophysical simulators and verify the `weft_studio` Rust crate compiles cleanly.",
        "expected": "All tool binaries compiled with `-O3 -march=native` and `cargo check` exits 0.",
        "pitfalls": "Ensure Rust `cargo` is on `PATH` and `tools/weft_studio/target` uses cached crates offline.",
    },

    # --- Phase 03: formal ---
    {
        "id": "03.1",
        "phase": "formal",
        "title": "Static Source Audit Across All Formal Lean Modules (`sorry` / custom `axiom` scan)",
        "safety": "read-only",
        "cmd": "python3 scripts/audit_lean_axioms.py",
        "files": ["scripts/audit_lean_axioms.py"],
        "purpose": "Fast regex/comment-aware scan across all `.lean` files in `formal/` verifying zero `sorry` placeholders and zero custom `axiom` declarations.",
        "expected": "Printed count of all audited `.lean` files with `Found 'sorry' occurrences: 0` and `Found 'axiom' occurrences: 0`.",
        "pitfalls": "Static scan alone does NOT typecheck or catch hidden `sorryAx` via metaprograms; always pair with `check_lean_axioms.py` and `verify_all_lean_kernel.sh`.",
    },
    {
        "id": "03.2",
        "phase": "formal",
        "title": "Honest Proof Inventory Audit (Genuine Mathlib vs Pure Core vs Template Placeholders)",
        "safety": "read-only",
        "cmd": "python3 scripts/verify_mathlib_proof_integrity.py",
        "files": ["scripts/verify_mathlib_proof_integrity.py"],
        "purpose": "Report exact, non-inflated counts of `Genuine_Mathlib` modules, `Pure_Core_Verified` modules, `Generic_Template_Placeholders` (`Stratum.Universal.*`), and `Failures`.",
        "expected": "Clean breakdown across all 551+ modules with `Failures=0`.",
        "pitfalls": "Never confuse `Generic_Template_Placeholders` (created by earlier batch runs) with domain-specific physics proofs.",
    },
    {
        "id": "03.3",
        "phase": "formal",
        "title": "Dry-Run Guarded Mathlib Protection Auditor",
        "safety": "read-only",
        "cmd": "python3 scripts/auto_upgrade_weft_mathlib.py",
        "files": ["scripts/auto_upgrade_weft_mathlib.py"],
        "purpose": "Inspect protection coverage across `formal/` (`WEFT:PROTECTED` markers and test/script-referenced denylist) in safe default dry-run mode.",
        "expected": "`[DRY-RUN] No files modified and no git commits created` and non-zero protected count covering all test-referenced modules.",
        "pitfalls": "Do NOT pass `--execute` expecting magic physics auto-generation; real domain proofs must be hand-written per specification.",
    },
    {
        "id": "03.4",
        "phase": "formal",
        "title": "Parallel `#print axioms` Check on All 18 Protected Vol XXXIII–XXXVI Physics Modules",
        "safety": "test",
        "cmd": "python3 scripts/check_lean_axioms.py --jobs 8 " + " ".join(PROTECTED_PHYSICS_MODULES),
        "files": ["scripts/check_lean_axioms.py"] + PROTECTED_PHYSICS_MODULES,
        "purpose": "Compile each hand-written ℝ/Mathlib physics module and query `#print axioms <decl>` for every theorem to prove dependency subset `{propext, Classical.choice, Quot.sound}`.",
        "expected": "All 18 modules print `OK ... axioms <= std` with exit code 0.",
        "pitfalls": "Remember inside-namespace open checks and unicode variable names (use ASCII `lamL` in Lean rather than `λL`).",
    },
    {
        "id": "03.5",
        "phase": "formal",
        "title": "Run Cached 91-Target Lean 4 Kernel + `#print axioms` Harness (Fast Path)",
        "safety": "test",
        "cmd": "bash scripts/verify_all_lean_kernel.sh",
        "files": ["scripts/verify_all_lean_kernel.sh", "scripts/run_lean_kernel_harness.py", "scripts/check_lean_certified.py"],
        "purpose": "Verify all 91 physics and architecture targets using content-addressed `.cache/weft_lean_verified/*.ok` keyed on source + `lean-toolchain` + `lake-manifest.json`.",
        "expected": "`✅ All 91 / 91 targets compiled and verified cleanly with Lean 4 kernel!` in < 5 seconds on warm cache.",
        "pitfalls": "Cache invalidates automatically on file/toolchain edits; run with `--no-cache` (step `03.6`) whenever auditing Mathlib artifacts directly.",
    },
    {
        "id": "03.6",
        "phase": "formal",
        "title": "Cold Uncached 91-Target Parallel Lean 4 Kernel + `#print axioms` Run",
        "safety": "test",
        "cmd": "bash scripts/verify_all_lean_kernel.sh --no-cache",
        "files": ["scripts/verify_all_lean_kernel.sh", "scripts/run_lean_kernel_harness.py"],
        "purpose": "Force a cold rebuild and `#print axioms` check of every target file across `--jobs` parallel workers (~60s vs ~6m sequential).",
        "expected": "`Cache hits: 0/91, Verified via #print axioms ⊆ std trio` and exit code 0.",
        "pitfalls": "Keep `--jobs` <= 8 on workstations to avoid Mathlib memory spikes when multiple `lake env lean` processes load `.olean` graphs concurrently.",
    },
    {
        "id": "03.7",
        "phase": "formal",
        "title": "Build Lean Modules via Lake (`lake build FormalSuite`)",
        "safety": "build",
        "cmd": "lake build FormalSuite",
        "files": ["lakefile.lean", "lean-toolchain", "lake-manifest.json"],
        "purpose": "Compile `.olean` build targets declared in `FormalSuite` roots (now including all 91 verified targets) via Lake.",
        "expected": "`Build completed successfully` with zero compiler errors.",
        "pitfalls": "If a file contains `sorry` or unknown identifiers, `lake build` fails immediately; keep `lakefile.lean` roots synchronized with `formal/*.lean`.",
    },
    {
        "id": "03.8",
        "phase": "formal",
        "title": "Regenerate Lean 4 Hyperlinked Theorem Atlas & Certified JSON Schema",
        "safety": "build",
        "cmd": "python3 scripts/build_lean_docs.py",
        "files": ["scripts/build_lean_docs.py", "docs/lean_docs/theorems_certified.json", "docs/lean_docs/index.html"],
        "purpose": "Parse all `formal/**/*.lean` modules and refresh `docs/lean_docs/theorems_certified.json` plus static HTML atlas `docs/lean_docs/index.html`.",
        "expected": "Summary line reporting total modules indexed and certified JSON/HTML output paths.",
        "pitfalls": "Run after adding or modifying any `.lean` file sotheorem browser counts remain accurate.",
    },

    # --- Phase 04: microkernels ---
    {
        "id": "04.1",
        "phase": "microkernels",
        "title": "Run C++ 46-Section Microkernel Correctness Harness",
        "safety": "test",
        "cmd": "./tests/test_microkernel_correctness",
        "files": ["tests/test_microkernel_correctness.cpp"],
        "purpose": "Execute property and algebraic identity assertions for all C++ AVX-512 quantum, optical, relativistic, condensed-matter, and Vol XXXIV–XXXVI microkernels.",
        "expected": "`ALL NEW C++ MICROKERNELS PASS 100% BIT-EXACT NUMERICAL VERIFICATION!` with exit code 0.",
        "pitfalls": "Always recompile (step `02.3`) after editing any microkernel header before executing.",
    },
    {
        "id": "04.2",
        "phase": "microkernels",
        "title": "Run Independent Scalar-Reference ULP/rtol Verification (`[50]`–`[61]`, `N=21`)",
        "safety": "test",
        "cmd": "./tests/test_microkernel_reference",
        "files": [
            "tests/test_microkernel_reference.cpp",
            "csrc/microkernel/weft_phononic_bandgap_microkernel.h",
            "csrc/microkernel/weft_qad_saw_cavity_microkernel.h",
            "csrc/microkernel/weft_optomechanical_squeezing_microkernel.h",
            "csrc/microkernel/weft_phonon_blockade_microkernel.h",
            "csrc/microkernel/weft_ergotropy_work_microkernel.h",
            "csrc/microkernel/weft_finite_time_landauer_microkernel.h",
            "csrc/microkernel/weft_quantum_refrigerator_microkernel.h",
            "csrc/microkernel/weft_thermal_rectification_microkernel.h",
            "csrc/microkernel/weft_eth_spectral_fluctuations_microkernel.h",
            "csrc/microkernel/weft_mbl_log_entanglement_microkernel.h",
            "csrc/microkernel/weft_pxp_quantum_scar_microkernel.h",
            "csrc/microkernel/weft_krylov_complexity_microkernel.h",
        ],
        "purpose": "Validate kernels `[50]`–`[61]` against independent mathematical scalar equations (`rtol=4e-15` algebraic, `1e-13` libm) across both 16 vector lanes and 5 odd scalar tail elements.",
        "expected": "`OK: kernels [50]-[61] match independent scalar references (rtol 4e-15 / 1e-13 for libm)`.",
        "pitfalls": "Also verifies kernel `[57]` produces distinct lane-varying values (`o1[N-1] > o1[0]`) rather than constant broadcasts.",
    },
    {
        "id": "04.3",
        "phase": "microkernels",
        "title": "Execute All Native C++ Makefile Suites (`make test-cpp`)",
        "safety": "test",
        "cmd": "make test-cpp",
        "files": ["Makefile", "tests/test_cycle21_kernels.cpp", "tests/test_avx512_recurrent_engine.cpp"],
        "purpose": "Compile and run `test_cycle21_kernels`, `test_avx512_recurrent_engine`, `test_microkernel_correctness`, and `test_microkernel_reference`.",
        "expected": "All four C++ native binaries build and exit 0.",
        "pitfalls": "Requires AVX-512F compiler support (`-mavx512f` and `-march=znver4`).",
    },
    {
        "id": "04.4",
        "phase": "microkernels",
        "title": "Run CPU-Pinned Median/IQR Hardware Cycle Profiler (All 61 Kernels)",
        "safety": "bench",
        "cmd": "./benchmarks/bench_microkernel_cycles | tee results/weft_microkernel_latest_benchmark.txt",
        "files": ["benchmarks/bench_microkernel_cycles.cpp", "results/weft_microkernel_latest_benchmark.txt"],
        "purpose": "Pin process to a single core (`sched_setaffinity`), warm caches, and collect 1000 RDTSCP samples per kernel across `[1]`–`[61]`, reporting median cycles and IQR.",
        "expected": "Banner showing pinned CPU core, per-kernel median cycles + `[IQR: ...]`, and `All 61 kernels profiled`.",
        "pitfalls": "On Zen 4 systems `rdtscp` quantized counters jump in ~47-cycle ticks on short kernels, so small kernels report median `47` cycles and `IQR: 0` or `47`.",
    },
    {
        "id": "04.5",
        "phase": "microkernels",
        "title": "Run Python AVX-512 VPOPCNTDQ Sub-Bit GEMV Microbenchmark",
        "safety": "bench",
        "cmd": "uv run python scripts/benchmark_avx512_gemv.py",
        "files": ["scripts/benchmark_avx512_gemv.py"],
        "purpose": "Measure Python-bound AVX-512 sub-bit GEMV throughput and verify speedup over dense FP32/INT8 baselines.",
        "expected": "Printed GOPS / throughput breakdown without runtime extension import errors.",
        "pitfalls": "Verify compiled `.so` extensions (`weft_avx512.so` / `weft_avx512.cpython-312-x86_64-linux-gnu.so`) match the active `.venv` Python ABI.",
    },

    # --- Phase 05: models ---
    {
        "id": "05.1",
        "phase": "models",
        "title": "Convert Dense `.safetensors` Checkpoint to Sub-Bit / Polytope `.weft` Container",
        "safety": "template",
        "cmd": "uv run weft convert --input <model.safetensors> --output <model.weft> --quant-mode e8_ldlq --u4-scales",
        "files": ["weft/cli.py", "weft/converter.py", "weft/format.py"],
        "purpose": "Run SVD/bitplane or E8/Leech24 lattice quantization (`subbit`, `e8_polytope`, `e8_ldlq`, `leech24_ldlq`, optional `--u4-scales`) and write a 64-byte aligned `.weft` binary container.",
        "expected": "Saved `.weft` container reporting effective BPW and compression duration.",
        "pitfalls": "Template command — replace `<model.safetensors>` and `<model.weft>` with real local paths; pass `--no-verify-checksum` to `weft serve` / `eval_fidelity.py` when skipping SHA-256 verification on trusted local NVMe.",
    },
    {
        "id": "05.2",
        "phase": "models",
        "title": "Inspect Single `.weft` Container or Multi-Shard Model Fleet Directory",
        "safety": "read-only",
        "cmd": "uv run weft inspect checkpoints/weft5_bitalg/weft2_foundation_5k.weft5 || true; ls -lh checkpoints/weft5_bitalg/",
        "files": ["weft/cli.py", "weft/format.py", "checkpoints/weft5_bitalg/weft2_foundation_5k.weft5"],
        "purpose": "Print tensor shapes, ranks, effective BPW, and metadata of packed sub-bit checkpoints.",
        "expected": "Human-readable layer table or container summary (use `.weft` directory/file for `weft inspect`).",
        "pitfalls": "`weft inspect` expects `.weft` v1/v2 `WeftModelContainer` containers or a directory of `*.weft` shards; `.weft3/.weft4/.weft5` raw headers are validated via `tests/test_microkernels.py`.",
    },
    {
        "id": "05.3",
        "phase": "models",
        "title": "Validate WEFT-3/4/5 Container Headers, 64B Alignment & Spectral Certificates",
        "safety": "test",
        "cmd": "uv run pytest tests/test_microkernels.py -v",
        "files": ["tests/test_microkernels.py", "checkpoints/weft3_vnni/weft2_foundation_5k.weft3", "checkpoints/weft4_bf16/weft2_foundation_5k.weft4", "checkpoints/weft5_bitalg/weft2_foundation_5k.weft5"],
        "purpose": "Verify `WEFTMOD\\x03`, `WEFTMOD\\x04`, and `WEFTMOD\\x05` 64-byte headers, 64-byte payload alignment, `< 1.0` spectral operator bounds, C++ correctness, and independent scalar reference tests.",
        "expected": "All 38 parametrized + C++ checks pass cleanly.",
        "pitfalls": "Requires built `./tests/test_microkernel_correctness` and `./tests/test_microkernel_reference` binaries (step `02.3` / `02.4`).",
    },
    {
        "id": "05.4",
        "phase": "models",
        "title": "Evaluate Sub-Bit Quantization Drift & Cosine Retention",
        "safety": "test",
        "cmd": "uv run python scripts/evaluate_quantization_drift.py",
        "files": ["scripts/evaluate_quantization_drift.py"],
        "purpose": "Quantify activation cosine similarity retention and weight quantization drift across sub-bit bitplane tiers.",
        "expected": "Drift metrics reported cleanly without exceeding spectral error bounds.",
        "pitfalls": "Check script flags if evaluating an external checkpoint directory.",
    },
    {
        "id": "05.5",
        "phase": "models",
        "title": "Audit Fleet Shards & Registry Parity",
        "safety": "read-only",
        "cmd": "uv run python scripts/audit_fleet_shards.py && python3 scripts/validate_model_registry.py",
        "files": ["scripts/audit_fleet_shards.py", "scripts/validate_model_registry.py", "FLEET_SHARD_INVENTORY.md"],
        "purpose": "Verify shard alignment, manifest parity, and registry metadata consistency across local model checkpoints.",
        "expected": "Zero discrepancy errors across tracked local fleet shards.",
        "pitfalls": "External HDD/NVMe model stores may not be mounted in sandboxed CI environments.",
    },

    # --- Phase 06: train ---
    {
        "id": "06.1",
        "phase": "train",
        "title": "Inspect Sub-Bit Pretraining Pipeline CLI & Hyperparameters",
        "safety": "read-only",
        "cmd": "uv run python scripts/run_pretrain_pipeline.py --help",
        "files": ["scripts/run_pretrain_pipeline.py", "weft/dataset_fineweb.py"],
        "purpose": "Inspect dataset, learning rate, sequence length, and checkpoint options for WEFT recurrent pretraining.",
        "expected": "Help banner printed with exit code 0.",
        "pitfalls": "Full pretraining runs require local tokenized shards and substantial compute time.",
    },
    {
        "id": "06.2",
        "phase": "train",
        "title": "Inspect Multi-Scale Sub-Bit Student Distillation Pipeline",
        "safety": "read-only",
        "cmd": "uv run python scripts/run_student_distillation.py --help",
        "files": ["scripts/run_student_distillation.py", "weft/distill_subbit_multiscale.py"],
        "purpose": "Review teacher-student multi-scale KD configuration for compressing dense transformer weights into WEFT sub-bit layers.",
        "expected": "Clean argparse usage output with exit code 0.",
        "pitfalls": "Ensure teacher and student checkpoints fit within available RAM/VRAM before launching distillation.",
    },
    {
        "id": "06.3",
        "phase": "train",
        "title": "Inspect Post-Pretrain SFT & GRPO Alignment Pipeline",
        "safety": "read-only",
        "cmd": "uv run python scripts/run_post_pretrain_align.py --help",
        "files": ["scripts/run_post_pretrain_align.py", "scripts/run_overnight_rlvr_pipeline.py"],
        "purpose": "Inspect supervised fine-tuning and GRPO / RLVR alignment entrypoints.",
        "expected": "Help output printed with exit code 0.",
        "pitfalls": "Long overnight runs should never be triggered accidentally inside CI checks.",
    },
    {
        "id": "06.4",
        "phase": "train",
        "title": "Verify Closed-Loop Lean 4 Autoformalization Self-Correction RLVR",
        "safety": "test",
        "cmd": "uv run pytest tests/test_lean_verifier.py -k \"self_correction or strict\" -v",
        "files": ["tests/test_lean_verifier.py", "weft/lean_verifier.py"],
        "purpose": "Verify iterative compiler-feedback proof repair (`LeanSelfCorrectionLoop`) and strict `verify_theorem_strict` rejection of `sorryAx` and custom axioms.",
        "expected": "2 passed in ~4s.",
        "pitfalls": "Relies on `lean` binary in `$PATH` or `~/.elan/bin/lean`.",
    },

    # --- Phase 07: serve ---
    {
        "id": "07.1",
        "phase": "serve",
        "title": "Launch Interactive Terminal Chat over `.weft` Model",
        "safety": "template",
        "cmd": "uv run weft chat --model <path/to/model.weft> --device cpu",
        "files": ["weft/cli.py", "weft/chat_cli.py"],
        "purpose": "Run interactive single-process terminal inference over a `.weft` sub-bit model container.",
        "expected": "Interactive REPL prompt printing generated tokens and tok/s telemetry.",
        "pitfalls": "Template command requiring a `.weft` model path; type `exit` to quit.",
    },
    {
        "id": "07.2",
        "phase": "serve",
        "title": "Inspect FastAPI Sub-Bit HTTP Inference Server",
        "safety": "read-only",
        "cmd": "uv run python scripts/serve_subbit_http.py --help",
        "files": ["scripts/serve_subbit_http.py", "weft/api_server.py"],
        "purpose": "Inspect Python FastAPI/Uvicorn serving flags for HTTP inference endpoints.",
        "expected": "Argparse usage output with exit code 0.",
        "pitfalls": "For production zero-copy low-latency serving and AVX-512 physics endpoints, prefer the native C++20 `build/weft-server`.",
    },
    {
        "id": "07.3",
        "phase": "serve",
        "title": "Start Native C++20 `build/weft-server` (Daemon Command)",
        "safety": "server",
        "cmd": "./build/weft-server checkpoints/weft5_bitalg/weft2_foundation_5k.weft5 8089",
        "files": ["csrc/cli/weft_server.cpp", "checkpoints/weft5_bitalg/weft2_foundation_5k.weft5"],
        "purpose": "Start native HTTP/SSE socket server binding port 8089 with `mmap` WEFT-5 weights, OpenAI `/v1/chat/completions`, micro-adapter swap, and all `/v1/physics/*` routes.",
        "expected": "`[SERVER] Native C++ Server listening on http://127.0.0.1:8089`.",
        "pitfalls": "Runs indefinitely in foreground; skipped automatically by `weft-cmd run` unless you run step `07.4` self-contained live probe.",
    },
    {
        "id": "07.4",
        "phase": "serve",
        "title": "Self-Contained Live Probe of `weft-server` Health, Adapters & Vol XXXIV–XXXVI Physics Endpoints",
        "safety": "test",
        "cmd": "python3 -c \"import subprocess,time,urllib.request; p=subprocess.Popen(['./build/weft-server','checkpoints/weft5_bitalg/weft2_foundation_5k.weft5','18099'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT); time.sleep(0.3)\ntry:\n  for ep,m in [('/health','GET'),('/v1/physics/optomechanical_squeezing_step','POST'),('/v1/physics/phonon_blockade_step','POST'),('/v1/physics/ergotropy_step','POST'),('/v1/physics/nanoscale_landauer_step','POST'),('/v1/physics/quantum_refrigerator_step','POST'),('/v1/physics/thermal_rectification_step','POST'),('/v1/physics/eth_spectral_step','POST'),('/v1/physics/mbl_entanglement_step','POST'),('/v1/physics/pxp_scar_step','POST'),('/v1/physics/krylov_growth_step','POST')]:\n    req=urllib.request.Request('http://127.0.0.1:18099'+ep,method=m,data=b'{}' if m=='POST' else None,headers={'Content-Type':'application/json'} if m=='POST' else {})\n    r=urllib.request.urlopen(req,timeout=5); print(ep,r.status,r.read().decode().strip())\nfinally:\n  p.terminate(); p.wait(timeout=3)\"",
        "files": ["csrc/cli/weft_server.cpp", "checkpoints/weft5_bitalg/weft2_foundation_5k.weft5"],
        "purpose": "Spawn ephemeral `build/weft-server` on port 18099, query `/health` + all 10 recent Vol XXXIV–XXXVI `/v1/physics/*` endpoints, verify JSON responses, and terminate cleanly.",
        "expected": "11 HTTP `200` JSON lines (`status:healthy` / `status:ok`).",
        "pitfalls": "CRITICAL: When using `curl -X POST` against `weft-server`, always pass `-d '{}'` (`Content-Length`) because raw empty POSTs without `Content-Length` wait for EOF or header termination cleanly when data is sent.",
    },

    # --- Phase 08: test ---
    {
        "id": "08.1",
        "phase": "test",
        "title": "Run Fast Verification Target (`make test-fast`)",
        "safety": "test",
        "cmd": "make test-fast",
        "files": ["Makefile", "scripts/verify_all_lean_kernel.sh", "tests/test_lean_verifier.py", "tests/test_microkernels.py", "tests/test_weft_cmd.py"],
        "purpose": "Execute cached 91-target Lean harness plus `test_lean_verifier.py`, `test_microkernels.py`, and `test_weft_cmd.py` in seconds.",
        "expected": "All targets and pytest suites pass rapidly cleanly.",
        "pitfalls": "Assumes C++ test binaries (`test_microkernel_correctness`, `test_microkernel_reference`) have already been compiled.",
    },
    {
        "id": "08.2",
        "phase": "test",
        "title": "Run Python Core Unit Tests (`make test-unit`)",
        "safety": "test",
        "cmd": "make test-unit",
        "files": ["Makefile", "tests/test_avx512_gemv.py", "tests/test_fused_swiglu_avx512.py", "tests/test_triton_recurrent_autograd.py"],
        "purpose": "Test AVX-512 GEMV, fused SwiGLU activations, and Triton/PyTorch recurrent autograd parity.",
        "expected": "Pytest exits 0 across all unit tests.",
        "pitfalls": "CUDA-specific Triton tests skip automatically on CPU-only environments.",
    },
    {
        "id": "08.3",
        "phase": "test",
        "title": "Run Regression Guardrails T1–T6 (`make test-regression`)",
        "safety": "test",
        "cmd": "make test-regression",
        "files": ["Makefile", "tests/test_regression_guardrails.py", "tests/test_packed_vs_dense.py", "tests/test_gate_and_scaling.py"],
        "purpose": "Verify packed vs dense numerical equivalence, scaling laws, gating bounds, and structural guardrails.",
        "expected": "Zero regressions across T1–T6 suites.",
        "pitfalls": "Requires `.venv/bin/pytest` with `torch` and `safetensors` installed.",
    },
    {
        "id": "08.4",
        "phase": "test",
        "title": "Run All Restored Domain Lean Integration Tests (`tests/test_lean_*.py`)",
        "safety": "test",
        "cmd": "uv run pytest tests/test_lean_*.py -q",
        "files": ["tests/test_lean_audio_cross_attention.py", "tests/test_lean_coding_syntax.py", "tests/test_lean_dimensionality_theorems.py", "tests/test_lean_verifier.py"],
        "purpose": "Verify every restored `formal/*.lean` module referenced by `tests/test_lean_*.py` compiles cleanly under `lean` without `sorry`/`axiom` substrings and passes companion tensor simulations.",
        "expected": "100% pass across all `test_lean_*.py` modules.",
        "pitfalls": "Never add literal words `sorry` or `axiom` (even inside comments) to these test-referenced `.lean` files.",
    },
    {
        "id": "08.5",
        "phase": "test",
        "title": "Run Neuromodulatory & Biological Simulation Tests",
        "safety": "test",
        "cmd": "uv run pytest tests/test_basal_forebrain_ach.py tests/test_cnf_escape_locomotion.py tests/test_dorsal_raphe_5ht.py tests/test_lateral_habenula.py tests/test_lc_ne_modulation.py tests/test_neuromodulatory_synthesis.py tests/test_thalamic_reticular_filtering.py tests/test_vta_dopamine_plasticity.py -q",
        "files": ["tests/test_basal_forebrain_ach.py", "tests/test_dorsal_raphe_5ht.py", "tests/test_vta_dopamine_plasticity.py"],
        "purpose": "Validate biophysical neuromodulation Python simulators and their Lean 4 invariant files.",
        "expected": "All neuromodulatory test files pass.",
        "pitfalls": "Keep protected `WEFT:PROTECTED` Lean counterparts intact.",
    },
    {
        "id": "08.6",
        "phase": "test",
        "title": "Run WEFT Architecture Benchmark & Gate Runner — Smoke Tier",
        "safety": "test",
        "cmd": "uv run python run_weft_suite.py --tier smoke --device cpu",
        "files": ["run_weft_suite.py", "weft_suite/tests_arch.py", "weft_suite/tests_conv.py", "weft_suite/tests_regress.py"],
        "purpose": "Run all 14 HARD gates (Track A architecture causality/recurrence/parity, Track B converter roundtrip, System hygiene).",
        "expected": "`SMOKE PASS (tiny CPU, not an empirical claim)` with 0 hard gate failures and `benchmark_results/<run_id>/SUMMARY.md` generated.",
        "pitfalls": "Smoke tier proves structural correctness on CPU only, never empirical perplexity scaling.",
    },
    {
        "id": "08.7",
        "phase": "test",
        "title": "Run WEFT Architecture Suite — Standard Tier (Training & MQAR Sweep)",
        "safety": "bench",
        "cmd": "uv run python run_weft_suite.py --tier standard --device cpu",
        "files": ["run_weft_suite.py", "weft_suite/tests_bench.py"],
        "purpose": "Execute Track A 100-step LM sweep, MQAR recall gate, needle retrieval, and throughput profiling.",
        "expected": "`STANDARD TIER PASSED` (or `STANDARD PASS (DIRTY TREE)` if uncommitted changes exist).",
        "pitfalls": "Takes noticeably longer on CPU than `--tier smoke`; switch to `--device cuda` when GPU is attached.",
    },

    # --- Phase 09: bench ---
    {
        "id": "09.1",
        "phase": "bench",
        "title": "Benchmark Asymmetric Tree vs Linear Speculative Decoding",
        "safety": "bench",
        "cmd": "uv run python scripts/benchmark_tree_vs_linear_speculation.py",
        "files": ["scripts/benchmark_tree_vs_linear_speculation.py", "weft/asymmetric_speculator.py"],
        "purpose": "Compare speculative verification acceptance depth and throughput between flat chains and tree drafts.",
        "expected": "Acceptance length and latency summary printed.",
        "pitfalls": "Verify draft/target tensor dimensions match selected CPU/GPU device.",
    },
    {
        "id": "09.2",
        "phase": "bench",
        "title": "Run Triton 3.9 Biophysical Microkernel Benchmarks",
        "safety": "bench",
        "cmd": "make bench-triton",
        "files": ["Makefile", "scripts/bench_triton_biophysical.py"],
        "purpose": "Profile Triton GPU biophysical kernels (skips or runs host fallback when no CUDA GPU is active).",
        "expected": "Kernel timing breakdown printed cleanly.",
        "pitfalls": "Requires NVIDIA CUDA + Triton on GPU hosts; inspect output before assuming GPU timing.",
    },
    {
        "id": "09.3",
        "phase": "bench",
        "title": "Profile Triton SRAM & Hopper/Blackwell TMA Readiness",
        "safety": "bench",
        "cmd": "make profile-triton-sram",
        "files": ["Makefile", "scripts/profile_triton_sram.py"],
        "purpose": "Analyze shared memory footprint, bank conflict patterns, and SM90/SM100 TMA tensor descriptor readiness.",
        "expected": "SRAM allocation metrics without shared memory overflow.",
        "pitfalls": "Static analysis / autotuner config verification.",
    },
    {
        "id": "09.4",
        "phase": "bench",
        "title": "Run WEFT GEMM Throughput Matrix Benchmark",
        "safety": "bench",
        "cmd": "uv run python benchmarks/benchmark_weft_gemm_throughput.py",
        "files": ["benchmarks/benchmark_weft_gemm_throughput.py"],
        "purpose": "Measure GEMM throughput across bitplane and dense baselines used by `make verify-all-tomes`.",
        "expected": "TFLOPS / GOPS table printed cleanly.",
        "pitfalls": "Close heavy background processes for low-variance timings.",
    },
    {
        "id": "09.5",
        "phase": "bench",
        "title": "Benchmark 4L-1024 Decode Throughput (`subbit` / `e8_ldlq` / `leech24_ldlq`)",
        "safety": "bench",
        "cmd": "uv run python scripts/bench_decode.py --tokens 32",
        "files": ["scripts/bench_decode.py", "weft/serve_any.py"],
        "purpose": "Measure end-to-end token generation throughput (`tok/s`, `ms/tok`) on CUDA (`CUDAGraph` + static KV-cache) or CPU.",
        "expected": "JSON summary reporting `tok_per_s` and `ms_per_tok` for each quantization mode.",
        "pitfalls": "Pass `--device cpu` to benchmark AVX-512 / PyTorch CPU decode explicitly.",
    },

    # --- Phase 10: docs ---
    {
        "id": "10.1",
        "phase": "docs",
        "title": "Audit 95 Technical Reports (`docs/PAPERS_REVISED` Scientific Gates)",
        "safety": "read-only",
        "cmd": "python3 scripts/audit_manuscripts.py",
        "files": ["scripts/audit_manuscripts.py"],
        "purpose": "Verify Tables 1 & 2, Target anchors, Figure 1 & 2 files, Discussion, 25 references, and required metadata headers across PAPER_142..236.",
        "expected": "`CI Audit PASSED: 100% of 95 papers (95 manuscripts) passed all 8 scientific gates.`",
        "pitfalls": "Scoped to `docs/PAPERS_REVISED/PAPER_*.md`; Volumes I–XXXVI in `docs/papers_nicholas_mynhardt/` follow `SCIENTIFIC_THINKING_CANON.md`.",
    },
    {
        "id": "10.2",
        "phase": "docs",
        "title": "Lint Markdown Structure, Balanced Math (`$` / `$$`) & Relative Links",
        "safety": "read-only",
        "cmd": "python3 scripts/lint_manuscripts.py",
        "files": ["scripts/lint_manuscripts.py", "docs/papers_nicholas_mynhardt/SCIENTIFIC_THINKING_CANON.md"],
        "purpose": "Detect unclosed code fences, unbalanced KaTeX delimiters, and broken relative markdown links across active corpus.",
        "expected": "Clean lint summary with zero fatal formatting issues.",
        "pitfalls": "Keep inline `$` balanced per line or escape literal currency `$` as `\\$`.",
    },
    {
        "id": "10.3",
        "phase": "docs",
        "title": "Validate Master BibTeX Citations & Formal Lean Manuscript Hyperlinks",
        "safety": "read-only",
        "cmd": "python3 scripts/validate_bibtex_citations.py && python3 scripts/validate_lean_hyperlinks.py",
        "files": ["scripts/validate_bibtex_citations.py", "scripts/validate_lean_hyperlinks.py"],
        "purpose": "Ensure deduplicated bibliography keys and Lean anchor links resolve to existing formal files.",
        "expected": "Zero missing bibliography or Lean target links.",
        "pitfalls": "Re-run after adding or renaming any chapter or Lean target module.",
    },
    {
        "id": "10.4",
        "phase": "docs",
        "title": "Full-Text Corpus Search Across WEFT Research Archive",
        "safety": "read-only",
        "cmd": "python3 tools/weft_corpus_search.py \"krylov\"",
        "files": ["tools/weft_corpus_search.py"],
        "purpose": "Search across manuscripts, Lean proofs, and index metadata for any keyword, theorem, or physical model.",
        "expected": "Ranked matching file snippets printed cleanly.",
        "pitfalls": "Quote multi-word search phrases.",
    },
    {
        "id": "10.5",
        "phase": "docs",
        "title": "Rebuild Single-File Offline Standalone HTML Reader (`dist/weft_reader.standalone.html`)",
        "safety": "build",
        "cmd": "python3 scripts/build_standalone_reader.py",
        "files": ["scripts/build_standalone_reader.py", "docs/reader/index.html", "docs/reader/search_index.json"],
        "purpose": "Inline SVG figures, styles, and search index JSON into a zero-dependency standalone ~21 MB HTML viewer.",
        "expected": "`Generated .../dist/weft_reader.standalone.html (21.xx MB)`.",
        "pitfalls": "`dist/` is gitignored; regenerate locally whenever reader JSON/SVGs change.",
    },
    {
        "id": "10.6",
        "phase": "docs",
        "title": "Rebuild Co-Citation D3 Network Graph",
        "safety": "build",
        "cmd": "make citation-graph",
        "files": ["Makefile", "scripts/build_citation_graph.py"],
        "purpose": "Update interactive citation network JSON/visualization assets.",
        "expected": "Clean graph export with exit code 0.",
        "pitfalls": "Run `validate-bibtex` beforehand to avoid dangling nodes.",
    },
    {
        "id": "10.7",
        "phase": "docs",
        "title": "Export Individual PDFs, Bind Monograph Volume IV & Package Wolfram Paclet",
        "safety": "build",
        "cmd": "make paclet && echo 'Optional heavy PDF export: make export-pdfs && make bind-monograph'",
        "files": ["Makefile", "scripts/export_manuscript_pdf.py", "scripts/bind_monograph_volume4.py", "wolfram/Paclet/WEFT/Kernel/WEFT.wl"],
        "purpose": "Bundle `dist/WEFT-4.0.0.paclet` immediately; invokes optional full LaTeX/PDF monograph export on demand.",
        "expected": "Updated `.paclet` archive in `dist/`.",
        "pitfalls": "`make export-pdfs` compiles 95 PDFs using 12 workers; run directly only when publishing full PDF kits.",
    },

    # --- Phase 11: new-domain ---
    {
        "id": "11.1",
        "phase": "new-domain",
        "title": "Step 1 — Author Chapter Manuscript Strictly Under `SCIENTIFIC_THINKING_CANON.md`",
        "safety": "template",
        "cmd": "cat docs/papers_nicholas_mynhardt/SCIENTIFIC_THINKING_CANON.md | sed -n '1,120p'",
        "files": ["docs/papers_nicholas_mynhardt/SCIENTIFIC_THINKING_CANON.md"],
        "purpose": "Write Stage 1 (Paradox) -> Stage 2 (Heuristics) -> Stage 3 (Math Deduction) -> Stage 4 (Bottlenecks) -> Stage 5 (Verified Invariants + exact theorem anchors) with honest `Working draft` status header.",
        "expected": "Manuscript markdown saved in `docs/papers_nicholas_mynhardt/volume_<num>_<slug>/<nn>_<TITLE>.md`.",
        "pitfalls": "Never label unreviewed physics claims as `Certified Rigorous`; anchor only exact Lean theorem names you actually proved.",
    },
    {
        "id": "11.2",
        "phase": "new-domain",
        "title": "Step 2 — Write `WEFT:PROTECTED` Mathlib ℝ Module (`formal/<Domain>Invariants.lean`)",
        "safety": "template",
        "cmd": "python3 scripts/check_lean_axioms.py formal/<Domain>Invariants.lean && echo 'Add stem to lakefile.lean + verify_all_lean_kernel.sh'",
        "files": ["scripts/check_lean_axioms.py", "lakefile.lean"],
        "purpose": "Begin file with `-- WEFT:PROTECTED`, `import Mathlib`, derive physical inequalities from hypotheses over `ℝ`/`ℕ` (never put conclusions in `structure` fields!), check `#print axioms <= {propext, Classical.choice, Quot.sound}` and zero linter warnings.",
        "expected": "`OK formal/<Domain>Invariants.lean: K decls, axioms <= std` and `lake build <Domain>Invariants` clean.",
        "pitfalls": "Avoid `sorry` and `axiom` everywhere (including comments if referenced by tests), and register the module stem in both `lakefile.lean` and `scripts/verify_all_lean_kernel.sh`.",
    },
    {
        "id": "11.3",
        "phase": "new-domain",
        "title": "Step 3 — Implement AVX-512 C++ Microkernel (`csrc/microkernel/weft_<domain>_microkernel.h`)",
        "safety": "template",
        "cmd": "ls -1 csrc/microkernel/weft_*.h | wc -l && head -n 40 csrc/microkernel/weft_krylov_complexity_microkernel.h",
        "files": ["csrc/microkernel/weft_krylov_complexity_microkernel.h", "csrc/microkernel/weft_pxp_quantum_scar_microkernel.h"],
        "purpose": "Vectorize the domain equation over 8-lane `zmm` (`_mm512_*_pd`), ensure per-lane inputs map cleanly to per-lane outputs (no constant broadcast), clamp physical domains, and provide a matching scalar epilogue tail.",
        "expected": "Header-only `WEFT_INLINE` function in `namespace weft::microkernel`.",
        "pitfalls": "Clamp domain denominators/arguments identically in SIMD body and scalar epilogue.",
    },
    {
        "id": "11.4",
        "phase": "new-domain",
        "title": "Step 4 — Add Invariant & Independent Scalar Reference Tests (`N=21`)",
        "safety": "template",
        "cmd": "tail -n 35 tests/test_microkernel_reference.cpp && tail -n 35 tests/test_microkernel_correctness.cpp",
        "files": ["tests/test_microkernel_reference.cpp", "tests/test_microkernel_correctness.cpp"],
        "purpose": "Add boundary/conservation checks to `test_microkernel_correctness.cpp` and add an independent equation-based scalar comparison (`N=21`, `rtol <= 4e-15` / `1e-13` libm) in `test_microkernel_reference.cpp`.",
        "expected": "Both binaries compile cleanly and pass with zero mismatches.",
        "pitfalls": "Write the scalar reference directly from the mathematical model equation — never call the kernel's own scalar helper.",
    },
    {
        "id": "11.5",
        "phase": "new-domain",
        "title": "Step 5 — Wire `[idx]` into CPU-Pinned Median/IQR Benchmark (`bench_microkernel_cycles.cpp`)",
        "safety": "template",
        "cmd": "tail -n 45 benchmarks/bench_microkernel_cycles.cpp",
        "files": ["benchmarks/bench_microkernel_cycles.cpp"],
        "purpose": "Add `#include`, `WARMUP=100`, `RUNS=1000`, `CycleStats`, increment total count banner, recompile `-O3 -march=znver4`, and pipe output to `results/weft_microkernel_latest_benchmark.txt`.",
        "expected": "Pinned Zen 4 median cycles and `[IQR: ...]` line appended.",
        "pitfalls": "Keep `volatile` consumer load inside timing loop so GCC does not dead-code-eliminate the microkernel.",
    },
    {
        "id": "11.6",
        "phase": "new-domain",
        "title": "Step 6 — Expose HTTP Microservice Route in `csrc/cli/weft_server.cpp` & Live-Probe",
        "safety": "template",
        "cmd": "grep -n 'POST /v1/physics/' csrc/cli/weft_server.cpp | tail -n 12",
        "files": ["csrc/cli/weft_server.cpp"],
        "purpose": "Include header, add `POST /v1/physics/<endpoint>`, recompile `build/weft-server`, launch ephemerally, and confirm HTTP `200` JSON response.",
        "expected": "Clean C++20 build and `{\"status\":\"ok\",...}` HTTP response.",
        "pitfalls": "Test POST routes with non-empty JSON body `-d '{}'` when using `curl`.",
    },
    {
        "id": "11.7",
        "phase": "new-domain",
        "title": "Step 7 — Update Target Lists & Synchronize Docs/Reader Artifacts",
        "safety": "template",
        "cmd": "grep -n 'TARGET_FILES' -A 5 scripts/verify_all_lean_kernel.sh && grep -n 'All .* targets' tests/test_lean_verifier.py",
        "files": ["scripts/verify_all_lean_kernel.sh", "tests/test_lean_verifier.py", "scripts/build_lean_docs.py", "scripts/build_standalone_reader.py"],
        "purpose": "Update `TARGET_FILES` count in `verify_all_lean_kernel.sh`, assertion in `tests/test_lean_verifier.py`, rebuild `theorems_certified.json` and `dist/weft_reader.standalone.html`.",
        "expected": "All target counts match 1:1 across CI scripts and pytest assertions.",
        "pitfalls": "Don't forget to match `test_lean_verifier.py`'s exact expected target total string.",
    },
    {
        "id": "11.8",
        "phase": "new-domain",
        "title": "Step 8 — Run `fast-verify` + Cold Lean Cache Check & Audit Chapter Anchor Links",
        "safety": "template",
        "cmd": "./weft-cmd run fast-verify && bash scripts/verify_all_lean_kernel.sh --no-cache",
        "files": ["scripts/run_lean_kernel_harness.py", "tests/test_weft_cmd.py"],
        "purpose": "Close all Lean, C++, reference, and Python regression gates after domain additions.",
        "expected": "Zero failures across every gate before local staging/commit.",
        "pitfalls": "Verify working tree cleanliness and `git status` — never push remotely.",
    },

    # --- Phase 12: release ---
    {
        "id": "12.1",
        "phase": "release",
        "title": "Audit Vector SVG Fidelity (`verify_vector_fidelity.py`)",
        "safety": "read-only",
        "cmd": "python3 scripts/verify_vector_fidelity.py",
        "files": ["scripts/verify_vector_fidelity.py"],
        "purpose": "Check XML validity, bounding boxes, and vector asset integrity across publication figures.",
        "expected": "Zero malformed or missing SVG assets.",
        "pitfalls": "Regenerate any broken SVG figures before packaging standalone HTML.",
    },
    {
        "id": "12.2",
        "phase": "release",
        "title": "Verify Hardware Energy & Compute BOM Specifications (`verify_hardware_boms.py`)",
        "safety": "read-only",
        "cmd": "python3 scripts/verify_hardware_boms.py",
        "files": ["scripts/verify_hardware_boms.py"],
        "purpose": "Validate Stratum hardware bill-of-materials energy and compute tables.",
        "expected": "BOM verification passes cleanly.",
        "pitfalls": "Ensure all BOM manifests exist locally.",
    },
    {
        "id": "12.3",
        "phase": "release",
        "title": "Execute Master QA Gatekeeper in CI Mode (`scripts/verify_fast_gate.sh --ci`)",
        "safety": "test",
        "cmd": "bash scripts/verify_fast_gate.sh --ci",
        "files": ["scripts/verify_fast_gate.sh"],
        "purpose": "Run sandbox-safe fast QA checks (unit tests, `lake build FormalSuite`, native server check if built).",
        "expected": "Clean completion banner (note: `--ci` explicitly skips host large-model checks).",
        "pitfalls": "Report `--ci` skips explicitly when stating gate coverage; full non-CI mode requires `/run/media/akarta/AI/models/`.",
    },
    {
        "id": "12.4",
        "phase": "release",
        "title": "Sign Local Release Artifacts (SHA-256 / SHA-512 Checksums)",
        "safety": "build",
        "cmd": "python3 scripts/sign_release_artifacts.py",
        "files": ["scripts/sign_release_artifacts.py", "RELEASE_CHECKSUMS.sha256"],
        "purpose": "Update cryptographic checksum manifests for reproducible offline distribution verification.",
        "expected": "Updated `RELEASE_CHECKSUMS.sha256`.",
        "pitfalls": "Only sign after all build, proof, and reader steps complete.",
    },
    {
        "id": "12.5",
        "phase": "release",
        "title": "Package Offline Academic Submission Bundle (Air-Gapped Local Only)",
        "safety": "build",
        "cmd": "python3 scripts/package_distribution_bundle.py",
        "files": ["scripts/package_distribution_bundle.py"],
        "purpose": "Create self-contained local distribution kit in `releases/` (zero remote upload / zero `git push`).",
        "expected": "Packaged archive verified cleanly under `releases/`.",
        "pitfalls": "Strict air-gap mandate: never run `git push` or external network syncs.",
    },
]

WORKFLOWS: dict[str, list[str]] = {
    "fast-verify": ["03.1", "03.2", "03.5", "04.1", "04.2", "08.4", "08.5"],
    "formal-verify": ["03.1", "03.2", "03.3", "03.4", "03.6", "03.7", "03.8"],
    "rebuild-native": ["02.1", "02.2", "02.3", "02.4", "02.5", "04.1", "04.2"],
    "sync-docs": ["03.8", "10.2", "10.3", "10.5", "10.6"],
    "qa-ci": ["01.1", "01.2", "03.1", "03.2", "03.5", "04.1", "04.2", "05.3", "07.4"],
}

PHASE_BY_KEY: dict[str, dict[str, str]] = {}
for ph in PHASES:
    PHASE_BY_KEY[ph["num"]] = ph
    PHASE_BY_KEY[str(int(ph["num"]))] = ph
    PHASE_BY_KEY[ph["slug"]] = ph

STEP_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in STEPS}


def steps_for_phase(slug: str) -> list[dict[str, Any]]:
    return [s for s in STEPS if s["phase"] == slug]


def cmd_overview() -> int:
    print("=" * 84)
    print("  STRATUM WEFT — IN-DEPTH STEP-BY-STEP REPOSITORY COMMAND (`./weft-cmd`)")
    print("=" * 84)
    print(f"{'Phase':<6} {'Slug':<14} {'Steps':<6} {'Description'}")
    print("-" * 84)
    for ph in PHASES:
        cnt = len(steps_for_phase(ph["slug"]))
        print(f"{ph['num']:<6} {ph['slug']:<14} {cnt:<6} {ph['title']}")
    print("-" * 84)
    print(f"Total: {len(PHASES)} phases, {len(STEPS)} documented steps.")
    print("\nNamed Workflows (usable with `./weft-cmd run <workflow> [--dry-run]`):")
    for wf, ids in WORKFLOWS.items():
        print(f"  - {wf:<16s} -> {', '.join(ids)}")
    print("\nSubcommands:")
    print("  ./weft-cmd overview                      Show this phase + workflow map")
    print("  ./weft-cmd list [--phase <num|slug>]     Compact table of step IDs and commands")
    print("  ./weft-cmd show <step|phase|all> [--markdown]")
    print("                                           Full step details (purpose, expected, pitfalls)")
    print("  ./weft-cmd search <query>                Search across steps, commands, files, pitfalls")
    print("  ./weft-cmd doctor                        Live non-destructive toolchain & repo check")
    print("  ./weft-cmd run <target> [--dry-run]      Execute a step ID, phase, or named workflow")
    print("  uv run weft playbook <...>               Same command exposed via `weft` Python CLI")
    return 0


def cmd_list(phase_filter: str | None) -> int:
    target_slug: str | None = None
    if phase_filter:
        ph = PHASE_BY_KEY.get(phase_filter.lower())
        if not ph:
            print(f"Unknown phase: {phase_filter}", file=sys.stderr)
            return 2
        target_slug = ph["slug"]

    print(f"{'ID':<6} {'Phase':<13} {'Type':<10} {'Title'}")
    print("-" * 84)
    for s in STEPS:
        if target_slug and s["phase"] != target_slug:
            continue
        print(f"{s['id']:<6} {s['phase']:<13} [{s['safety']:<8}] {s['title']}")
    return 0


def _format_step_text(s: dict[str, Any]) -> str:
    files_str = "\n    ".join(s["files"]) if s["files"] else "(none)"
    return (
        f"[{s['id']}] ({s['phase']} / {s['safety']}) {s['title']}\n"
        f"  Command:\n    {s['cmd']}\n"
        f"  Purpose:\n    {s['purpose']}\n"
        f"  Key Files:\n    {files_str}\n"
        f"  Expected Output:\n    {s['expected']}\n"
        f"  Pitfalls:\n    {s['pitfalls']}\n"
    )


def _format_step_markdown(s: dict[str, Any]) -> str:
    files_md = ", ".join(f"`{f}`" for f in s["files"]) if s["files"] else "_none_"
    return (
        f"### `{s['id']}` — {s['title']}  \n"
        f"**Phase:** `{s['phase']}` | **Type:** `{s['safety']}`\n\n"
        f"```bash\n{s['cmd']}\n```\n\n"
        f"- **Purpose:** {s['purpose']}\n"
        f"- **Key Files:** {files_md}\n"
        f"- **Expected Output:** {s['expected']}\n"
        f"- **Pitfalls:** {s['pitfalls']}\n\n"
    )


def cmd_show(target: str, markdown: bool) -> int:
    t_low = target.lower()
    if t_low == "all":
        selected_phases = PHASES
    elif target in STEP_BY_ID:
        s = STEP_BY_ID[target]
        print(_format_step_markdown(s) if markdown else _format_step_text(s))
        return 0
    elif t_low in PHASE_BY_KEY:
        selected_phases = [PHASE_BY_KEY[t_low]]
    else:
        print(f"Unknown step, phase, or target: {target}", file=sys.stderr)
        return 2

    if markdown:
        if t_low == "all":
            print("# WEFT Complete Step-by-Step Operational Playbook\n")
            print("Generated deterministically by `./weft-cmd show all --markdown`.\n")
            print("| Phase | Slug | Steps | Focus |")
            print("| :--- | :--- | :---: | :--- |")
            for ph in PHASES:
                print(f"| `{ph['num']}` | `{ph['slug']}` | {len(steps_for_phase(ph['slug']))} | {ph['title']} |")
            print("\n---\n")
        for ph in selected_phases:
            print(f"## Phase {ph['num']} (`{ph['slug']}`): {ph['title']}\n")
            for s in steps_for_phase(ph["slug"]):
                print(_format_step_markdown(s), end="")
    else:
        for ph in selected_phases:
            print("=" * 84)
            print(f"PHASE {ph['num']} ({ph['slug']}): {ph['title']}")
            print("=" * 84)
            for s in steps_for_phase(ph["slug"]):
                print(_format_step_text(s))
    return 0


def cmd_search(query: str) -> int:
    q = query.lower()
    hits = []
    for s in STEPS:
        blob = " ".join([
            s["id"], s["phase"], s["title"], s["safety"], s["cmd"],
            s["purpose"], s["expected"], s["pitfalls"], " ".join(s["files"]),
        ]).lower()
        if q in blob:
            hits.append(s)
    if not hits:
        print(f"No steps matched query: {query!r}")
        return 1
    print(f"Found {len(hits)} step(s) matching {query!r}:\n")
    for s in hits:
        print(_format_step_text(s))
    return 0


def _capture(cmd: list[str]) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=10)
        return r.returncode, (r.stdout or r.stderr).strip()
    except Exception as e:
        return 1, str(e)


def cmd_doctor() -> int:
    print("=" * 84)
    print("  WEFT LIVE WORKSPACE DIAGNOSTICS (`./weft-cmd doctor`)")
    print("=" * 84)

    _, branch = _capture(["git", "branch", "--show-current"])
    _, head = _capture(["git", "rev-parse", "--short=12", "HEAD"])
    _, status_out = _capture(["git", "status", "--short"])
    dirty_cnt = len([l for l in status_out.splitlines() if l.strip()])

    print(f"Repo Root:         {REPO_ROOT}")
    print(f"Git Branch / HEAD: {branch} @ {head} (dirty entries: {dirty_cnt})")
    print(f"Air-Gap Policy:    ENFORCED (zero remote push / network operations)")

    checks = [
        ("Python .venv", str(REPO_ROOT / ".venv" / "bin" / "python"), ["--version"]),
        ("g++", shutil.which("g++") or "", ["--version"]),
        ("lean", shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean"), ["--version"]),
        ("lake", shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake"), ["--version"]),
        ("cargo", shutil.which("cargo") or "", ["--version"]),
    ]
    for label, path_bin, args in checks:
        if path_bin and os.path.exists(path_bin):
            rc, out = _capture([path_bin] + args)
            line = out.splitlines()[0] if out else "(ok)"
            print(f"  [OK]   {label:<16s} {line}")
        else:
            print(f"  [MISS] {label:<16s} not found")

    mathlib_link = REPO_ROOT / ".lake" / "packages" / "mathlib"
    print(f"  [{'OK' if mathlib_link.exists() else 'MISS'}]   {'Mathlib pkg':<16s} {mathlib_link}")

    bins = [
        "build/weft-server",
        "build/weft-cli",
        "tests/test_microkernel_correctness",
        "tests/test_microkernel_reference",
        "benchmarks/bench_microkernel_cycles",
        "dist/weft_reader.standalone.html",
    ]
    print("\nKey Compiled Artifacts:")
    all_ok = True
    for b in bins:
        p = REPO_ROOT / b
        if p.exists():
            sz = p.stat().st_size
            print(f"  [OK]   {b:<40s} ({sz:,} bytes)")
        else:
            print(f"  [MISS] {b}")
            if b in {"build/weft-server", "tests/test_microkernel_correctness", "tests/test_microkernel_reference", "benchmarks/bench_microkernel_cycles"}:
                all_ok = False

    ukernels = list((REPO_ROOT / "csrc" / "microkernel").glob("weft_*.h"))
    lean_files = list((REPO_ROOT / "formal").glob("**/*.lean"))
    rc_inv, inv_out = _capture([sys.executable, "scripts/verify_mathlib_proof_integrity.py"])
    print("\nSubsystem Counts:")
    print(f"  Microkernel headers (csrc/microkernel/weft_*.h): {len(ukernels)}")
    print(f"  Total Lean files (formal/**/*.lean):           {len(lean_files)}")
    if rc_inv == 0 and inv_out:
        print(f"  {inv_out}")
    print("=" * 84)
    return 0 if all_ok else 1


def _resolve_run_targets(target: str) -> list[dict[str, Any]]:
    if target in WORKFLOWS:
        return [STEP_BY_ID[sid] for sid in WORKFLOWS[target]]
    if target in STEP_BY_ID:
        return [STEP_BY_ID[target]]
    t_low = target.lower()
    if t_low in PHASE_BY_KEY:
        return steps_for_phase(PHASE_BY_KEY[t_low]["slug"])
    return []


def cmd_run(target: str, dry_run: bool, continue_on_error: bool) -> int:
    selected = _resolve_run_targets(target)
    if not selected:
        print(f"Unknown run target (step ID, phase, or workflow): {target}", file=sys.stderr)
        print(f"Valid workflows: {', '.join(WORKFLOWS)}", file=sys.stderr)
        return 2

    explicit_single = target in STEP_BY_ID
    print("=" * 84)
    print(f"  WEFT-CMD RUNNER | Target: `{target}` | Steps: {len(selected)} | dry_run={dry_run}")
    print("=" * 84)

    summary: list[tuple[str, str, str, float]] = []
    failures = 0

    for s in selected:
        sid = s["id"]
        if s["safety"] in {"template", "server"} and not (explicit_single and dry_run):
            note = f"SKIP ({s['safety']} requires manual arguments or foreground daemon)"
            print(f"[{sid}] {note}: {s['title']}")
            summary.append((sid, "SKIP", s["title"], 0.0))
            continue

        if dry_run:
            print(f"[{sid}] DRY-RUN: {s['cmd']}")
            summary.append((sid, "DRY", s["title"], 0.0))
            continue

        print(f"\n>>> [{sid}] {s['title']}")
        print(f"    $ {s['cmd']}")
        t0 = time.monotonic()
        r = subprocess.run(["bash", "-lc", s["cmd"]], cwd=str(REPO_ROOT))
        dt = time.monotonic() - t0
        if r.returncode == 0:
            summary.append((sid, "PASS", s["title"], dt))
        else:
            failures += 1
            summary.append((sid, f"FAIL({r.returncode})", s["title"], dt))
            print(f"!!! Step [{sid}] failed with exit code {r.returncode}", file=sys.stderr)
            if not continue_on_error:
                break

    print("\n" + "-" * 84)
    for sid, st, title, dt in summary:
        print(f"  {sid:<6} {st:<9} {dt:6.2f}s  {title}")
    print("-" * 84)
    print(f"Result: {'FAILED' if failures else 'OK'} ({failures} failures across {len(summary)} processed steps)")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weft-cmd",
        description="WEFT In-Depth Whole-Repo Step-by-Step Playbook & Runner",
    )
    sub = p.add_subparsers(dest="subcommand")

    sub.add_parser("overview", help="Show 12-phase summary table and named workflows")

    lp = sub.add_parser("list", help="List steps in compact table form")
    lp.add_argument("--phase", default=None, help="Filter by phase number (01..12) or slug")

    sp = sub.add_parser("show", help="Show detailed step instructions (purpose, expected, pitfalls)")
    sp.add_argument("target", help="Step ID (e.g. 04.2), phase (e.g. microkernels), or `all`")
    sp.add_argument("--markdown", action="store_true", help="Emit GitHub-Flavored Markdown")

    fp = sub.add_parser("search", help="Case-insensitive search across all steps")
    fp.add_argument("query", help="Keyword to search")

    sub.add_parser("doctor", help="Run non-destructive toolchain & repository diagnostics")

    rp = sub.add_parser("run", help="Execute a step ID, phase, or named workflow")
    rp.add_argument("target", help="Step ID, phase, or workflow (`fast-verify`, `formal-verify`, `rebuild-native`, `sync-docs`, `qa-ci`)")
    rp.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    rp.add_argument("--continue-on-error", action="store_true", help="Continue remaining steps after a failure")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand in (None, "overview"):
        return cmd_overview()
    if args.subcommand == "list":
        return cmd_list(args.phase)
    if args.subcommand == "show":
        return cmd_show(args.target, args.markdown)
    if args.subcommand == "search":
        return cmd_search(args.query)
    if args.subcommand == "doctor":
        return cmd_doctor()
    if args.subcommand == "run":
        return cmd_run(args.target, args.dry_run, args.continue_on_error)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
