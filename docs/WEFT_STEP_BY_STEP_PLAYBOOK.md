# WEFT Complete Step-by-Step Operational Playbook

Generated deterministically by `./weft-cmd show all --markdown`.

| Phase | Slug | Steps | Focus |
| :--- | :--- | :---: | :--- |
| `01` | `env` | 4 | Environment, CPU Features, Lean 4 & Air-Gap Preflight |
| `02` | `build` | 6 | Native C++20 / AVX-512 Binaries & Rust Studio Build |
| `03` | `formal` | 8 | Lean 4 & Mathlib Formal Verification + `#print axioms` Audits |
| `04` | `microkernels` | 5 | AVX-512 Physics Microkernels: Correctness, Scalar Reference & Zen 4 Profiling |
| `05` | `models` | 5 | Sub-Bit (.weft3/.weft4/.weft5/.weft) Conversion, Inspection & Quantization Drift |
| `06` | `train` | 4 | Pretraining, Multi-Scale Distillation, SFT/GRPO Alignment & RLVR |
| `07` | `serve` | 4 | Interactive Chat, FastAPI & Native C++20 Inference + Physics Microservices |
| `08` | `test` | 7 | Full Pytest, Regression Guardrails & Architecture Verification Tiers |
| `09` | `bench` | 5 | Speculative Decoding, Triton Kernels & GEMM Throughput Benchmarks |
| `10` | `docs` | 7 | Manuscript Audits, KaTeX Linting, Offline HTML Reader & Monograph Exports |
| `11` | `new-domain` | 8 | End-to-End Recipe: Adding a New WEFT Canon Volume/Chapter + Formal + Kernel + API |
| `12` | `release` | 5 | Vector/BOM Audits, QA Gatekeeper, Checksums & Local Bundle Packaging |

---

## Phase 01 (`env`): Environment, CPU Features, Lean 4 & Air-Gap Preflight

### `01.1` — Verify Python (.venv / uv), compiler toolchain, and editable package  
**Phase:** `env` | **Type:** `read-only`

```bash
.venv/bin/python --version && uv --version && g++ --version | head -n 1 && python3 -c "import weft; print(weft.__file__)"
```

- **Purpose:** Confirm Python 3.12 virtualenv, `uv`, `g++`, and editable `weft` package imports match `pyproject.toml`.
- **Key Files:** `pyproject.toml`, `uv.lock`, `weft/cli.py`
- **Expected Output:** Python 3.12.x, uv version, GCC supporting `-march=znver4` + `-std=c++20`, and `weft/__init__.py` path inside repo.
- **Pitfalls:** Bare system `python3` lacks `torch`/`transformers`/`pytest`; use `.venv/bin/python` or `uv run` for ML and pytest targets.

### `01.2` — Check host CPU AVX-512 VNNI / BF16 / VPOPCNTDQ / BITALG flags  
**Phase:** `env` | **Type:** `read-only`

```bash
uv run python scripts/check_cpu_vnni.py && grep -m1 -oE 'avx512[^ ]*' /proc/cpuinfo | sort -u | tr '\n' ' '; echo
```

- **Purpose:** Verify silicon ISA extensions needed by native AVX-512 GEMV and physics microkernels before running `-march=znver4` binaries.
- **Key Files:** `scripts/check_cpu_vnni.py`
- **Expected Output:** Presence of `avx512f`, `avx512_vnni`, `avx512_bf16`, `avx512_vpopcntdq`, `avx512_bitalg` on Zen 4 hosts.
- **Pitfalls:** Compiling with `-march=znver4` on older AVX2-only hosts will raise `SIGILL` at runtime; check CPU flags first.

### `01.3` — Verify Lean 4.33.1 toolchain, symlinked Mathlib cache & air-gap remotes  
**Phase:** `env` | **Type:** `read-only`

```bash
cat lean-toolchain && lean --version && ls -la .lake/packages/mathlib 2>/dev/null || ls -la .lake/packages && git status --short | head -n 20
```

- **Purpose:** Confirm Lean compiler version matches `lean-toolchain`, `.lake/packages` resolves locally (no network download), and inspect working tree.
- **Key Files:** `lean-toolchain`, `lakefile.lean`, `lake-manifest.json`
- **Expected Output:** Lean 4.33.1, local `.lake/packages` resolution cleanly intact, clean or known working tree.
- **Pitfalls:** Do NOT run `lake update` or `git push` (workspace operates strictly air-gapped with zero remote network operations).

### `01.4` — Audit filesystem storage & large checkpoint directories  
**Phase:** `env` | **Type:** `read-only`

```bash
df -h /home . && git rev-parse HEAD && git branch --show-current
```

- **Purpose:** Record baseline HEAD commit, branch, and free disk space before compiling binaries, benchmarks, or standalone artifacts.
- **Key Files:** `FLEET_SHARD_INVENTORY.md`, `.gitignore`
- **Expected Output:** Ample free space (>200 GB on `/home`) and exact 40-char HEAD hash.
- **Pitfalls:** Building PDFs, C++ objects, or Lake build artifacts can consume gigabytes if disk headroom is tight.

## Phase 02 (`build`): Native C++20 / AVX-512 Binaries & Rust Studio Build

### `02.1` — Compile Native C++20 HTTP/SSE & Physics Microservice Server (`build/weft-server`)  
**Phase:** `build` | **Type:** `build`

```bash
mkdir -p build && g++ -O3 -march=znver4 -std=c++20 -I. -Icsrc -Icsrc/include -Icsrc/engine -Iinclude -lpthread csrc/cli/weft_server.cpp -o build/weft-server
```

- **Purpose:** Build the zero-dependency C++20 `mmap` sub-bit HTTP/SSE inference server exposing chat, adapter hot-swap, and all `/v1/physics/*` routes.
- **Key Files:** `csrc/cli/weft_server.cpp`, `csrc/microkernel/weft_microkernel_specs.h`
- **Expected Output:** Exit code 0 producing executable `build/weft-server` with zero compiler errors.
- **Pitfalls:** Always include `-I. -Icsrc -Icsrc/include -Icsrc/engine -Iinclude -lpthread` so microkernel headers and POSIX threads link properly.

### `02.2` — Compile Native C++ CLI (`build/weft-cli`)  
**Phase:** `build` | **Type:** `build`

```bash
mkdir -p build && g++ -O3 -march=znver4 -std=c++20 -I. -Icsrc -Icsrc/include -Icsrc/engine -Iinclude csrc/cli/weft_cli.cpp -o build/weft-cli
```

- **Purpose:** Compile the standalone zero-copy `mmap` C++ CLI binary used by release gatekeeper layer-throughput checks.
- **Key Files:** `csrc/cli/weft_cli.cpp`
- **Expected Output:** Exit code 0 producing executable `build/weft-cli`.
- **Pitfalls:** Gatekeeper script `verify_fast_gate.sh` expects `build/weft-cli` whenever `/run/media/akarta/AI/models/gemma-4-E2B-it-subbit.weft` is mounted.

### `02.3` — Compile AVX-512 Microkernel Correctness Test Binary (`tests/test_microkernel_correctness`)  
**Phase:** `build` | **Type:** `build`

```bash
g++ -O3 -march=znver4 -I. tests/test_microkernel_correctness.cpp -o tests/test_microkernel_correctness
```

- **Purpose:** Build all 46 invariant & bit-exact property assertions covering quantum, optical, relativistic, condensed-matter, and physics kernels.
- **Key Files:** `tests/test_microkernel_correctness.cpp`
- **Expected Output:** Clean compilation into `tests/test_microkernel_correctness`.
- **Pitfalls:** Uses `-march=znver4` to emit true 512-bit AVX-512 instructions rather than scalar fallbacks.

### `02.4` — Compile Independent Scalar Reference Suite (`tests/test_microkernel_reference`)  
**Phase:** `build` | **Type:** `build`

```bash
g++ -O3 -march=znver4 -I. tests/test_microkernel_reference.cpp -o tests/test_microkernel_reference
```

- **Purpose:** Build independent mathematical reference tests (`N=21`: 16 SIMD lanes + 5 scalar tail lanes) for kernels `[50]`–`[61]`.
- **Key Files:** `tests/test_microkernel_reference.cpp`
- **Expected Output:** Clean compilation into `tests/test_microkernel_reference`.
- **Pitfalls:** Tests both vector loop body and odd scalar tail; never skip compiling after editing any `csrc/microkernel/*.h` header.

### `02.5` — Compile CPU-Pinned Median/IQR Cycle Profiler (`benchmarks/bench_microkernel_cycles`)  
**Phase:** `build` | **Type:** `build`

```bash
g++ -O3 -march=znver4 -I. benchmarks/bench_microkernel_cycles.cpp -o benchmarks/bench_microkernel_cycles
```

- **Purpose:** Compile the RDTSC/RDTSCP hardware cycle benchmark across all 61 kernels with Linux `sched_setaffinity` pinning and IQR spread reporting.
- **Key Files:** `benchmarks/bench_microkernel_cycles.cpp`
- **Expected Output:** Clean compilation into `benchmarks/bench_microkernel_cycles`.
- **Pitfalls:** Requires Linux `<sched.h>` for core pinning (guarded via `#ifdef __linux__`).

### `02.6` — Compile Biophysical C++ Tools & Typecheck Rust Studio  
**Phase:** `build` | **Type:** `build`

```bash
bash scripts/build_tools_binaries.sh && cargo check --manifest-path tools/weft_studio/Cargo.toml
```

- **Purpose:** Build the `tools/weft_bench_*` C++ biophysical simulators and verify the `weft_studio` Rust crate compiles cleanly.
- **Key Files:** `scripts/build_tools_binaries.sh`, `tools/weft_studio/Cargo.toml`
- **Expected Output:** All tool binaries compiled with `-O3 -march=native` and `cargo check` exits 0.
- **Pitfalls:** Ensure Rust `cargo` is on `PATH` and `tools/weft_studio/target` uses cached crates offline.

## Phase 03 (`formal`): Lean 4 & Mathlib Formal Verification + `#print axioms` Audits

### `03.1` — Static Source Audit Across All Formal Lean Modules (`sorry` / custom `axiom` scan)  
**Phase:** `formal` | **Type:** `read-only`

```bash
python3 scripts/audit_lean_axioms.py
```

- **Purpose:** Fast regex/comment-aware scan across all `.lean` files in `formal/` verifying zero `sorry` placeholders and zero custom `axiom` declarations.
- **Key Files:** `scripts/audit_lean_axioms.py`
- **Expected Output:** Printed count of all audited `.lean` files with `Found 'sorry' occurrences: 0` and `Found 'axiom' occurrences: 0`.
- **Pitfalls:** Static scan alone does NOT typecheck or catch hidden `sorryAx` via metaprograms; always pair with `check_lean_axioms.py` and `verify_all_lean_kernel.sh`.

### `03.2` — Honest Proof Inventory Audit (Genuine Mathlib vs Pure Core vs Template Placeholders)  
**Phase:** `formal` | **Type:** `read-only`

```bash
python3 scripts/verify_mathlib_proof_integrity.py
```

- **Purpose:** Report exact, non-inflated counts of `Genuine_Mathlib` modules, `Pure_Core_Verified` modules, `Generic_Template_Placeholders` (`Stratum.Universal.*`), and `Failures`.
- **Key Files:** `scripts/verify_mathlib_proof_integrity.py`
- **Expected Output:** Clean breakdown across all 551+ modules with `Failures=0`.
- **Pitfalls:** Never confuse `Generic_Template_Placeholders` (created by earlier batch runs) with domain-specific physics proofs.

### `03.3` — Dry-Run Guarded Mathlib Protection Auditor  
**Phase:** `formal` | **Type:** `read-only`

```bash
python3 scripts/auto_upgrade_weft_mathlib.py
```

- **Purpose:** Inspect protection coverage across `formal/` (`WEFT:PROTECTED` markers and test/script-referenced denylist) in safe default dry-run mode.
- **Key Files:** `scripts/auto_upgrade_weft_mathlib.py`
- **Expected Output:** `[DRY-RUN] No files modified and no git commits created` and non-zero protected count covering all test-referenced modules.
- **Pitfalls:** Do NOT pass `--execute` expecting magic physics auto-generation; real domain proofs must be hand-written per specification.

### `03.4` — Parallel `#print axioms` Check on All 18 Protected Vol XXXIII–XXXVI Physics Modules  
**Phase:** `formal` | **Type:** `test`

```bash
python3 scripts/check_lean_axioms.py --jobs 8 formal/HawkingPageCurveIslandInvariants.lean formal/TraversableWormholeTeleportationInvariants.lean formal/AdSCFTDictionaryRenormalizationInvariants.lean formal/RyuTakayanagiMinimalSurfaceInvariants.lean formal/SYKQuantumChaosSchwarzianInvariants.lean formal/ChernSimonsKauffmanBracketInvariants.lean formal/PhononicBandgapTopologicalAcousticsInvariants.lean formal/CircuitQuantumAcoustodynamicsInvariants.lean formal/OptomechanicalGroundStateSqueezingInvariants.lean formal/PhononBlockadeNonClassicalStatesInvariants.lean formal/QuantumCoherenceWorkExtractionInvariants.lean formal/NanoscaleLandauerDissipationInvariants.lean formal/AutonomousQuantumAbsorptionRefrigeratorInvariants.lean formal/AnomalousThermalRectificationDiodeInvariants.lean formal/EigenstateThermalizationHypothesisInvariants.lean formal/ManyBodyLocalizationLBitsInvariants.lean formal/QuantumManyBodyScarsPXPInvariants.lean formal/OperatorGrowthKrylovComplexityInvariants.lean
```

- **Purpose:** Compile each hand-written ℝ/Mathlib physics module and query `#print axioms <decl>` for every theorem to prove dependency subset `{propext, Classical.choice, Quot.sound}`.
- **Key Files:** `scripts/check_lean_axioms.py`, `formal/HawkingPageCurveIslandInvariants.lean`, `formal/TraversableWormholeTeleportationInvariants.lean`, `formal/AdSCFTDictionaryRenormalizationInvariants.lean`, `formal/RyuTakayanagiMinimalSurfaceInvariants.lean`, `formal/SYKQuantumChaosSchwarzianInvariants.lean`, `formal/ChernSimonsKauffmanBracketInvariants.lean`, `formal/PhononicBandgapTopologicalAcousticsInvariants.lean`, `formal/CircuitQuantumAcoustodynamicsInvariants.lean`, `formal/OptomechanicalGroundStateSqueezingInvariants.lean`, `formal/PhononBlockadeNonClassicalStatesInvariants.lean`, `formal/QuantumCoherenceWorkExtractionInvariants.lean`, `formal/NanoscaleLandauerDissipationInvariants.lean`, `formal/AutonomousQuantumAbsorptionRefrigeratorInvariants.lean`, `formal/AnomalousThermalRectificationDiodeInvariants.lean`, `formal/EigenstateThermalizationHypothesisInvariants.lean`, `formal/ManyBodyLocalizationLBitsInvariants.lean`, `formal/QuantumManyBodyScarsPXPInvariants.lean`, `formal/OperatorGrowthKrylovComplexityInvariants.lean`
- **Expected Output:** All 18 modules print `OK ... axioms <= std` with exit code 0.
- **Pitfalls:** Remember inside-namespace open checks and unicode variable names (use ASCII `lamL` in Lean rather than `λL`).

### `03.5` — Run Cached 91-Target Lean 4 Kernel + `#print axioms` Harness (Fast Path)  
**Phase:** `formal` | **Type:** `test`

```bash
bash scripts/verify_all_lean_kernel.sh
```

- **Purpose:** Verify all 91 physics and architecture targets using content-addressed `.cache/weft_lean_verified/*.ok` keyed on source + `lean-toolchain` + `lake-manifest.json`.
- **Key Files:** `scripts/verify_all_lean_kernel.sh`, `scripts/run_lean_kernel_harness.py`, `scripts/check_lean_certified.py`
- **Expected Output:** `✅ All 91 / 91 targets compiled and verified cleanly with Lean 4 kernel!` in < 5 seconds on warm cache.
- **Pitfalls:** Cache invalidates automatically on file/toolchain edits; run with `--no-cache` (step `03.6`) whenever auditing Mathlib artifacts directly.

### `03.6` — Cold Uncached 91-Target Parallel Lean 4 Kernel + `#print axioms` Run  
**Phase:** `formal` | **Type:** `test`

```bash
bash scripts/verify_all_lean_kernel.sh --no-cache
```

- **Purpose:** Force a cold rebuild and `#print axioms` check of every target file across `--jobs` parallel workers (~60s vs ~6m sequential).
- **Key Files:** `scripts/verify_all_lean_kernel.sh`, `scripts/run_lean_kernel_harness.py`
- **Expected Output:** `Cache hits: 0/91, Verified via #print axioms ⊆ std trio` and exit code 0.
- **Pitfalls:** Keep `--jobs` <= 8 on workstations to avoid Mathlib memory spikes when multiple `lake env lean` processes load `.olean` graphs concurrently.

### `03.7` — Build Lean Modules via Lake (`lake build FormalSuite`)  
**Phase:** `formal` | **Type:** `build`

```bash
lake build FormalSuite
```

- **Purpose:** Compile `.olean` build targets declared in `FormalSuite` roots (now including all 91 verified targets) via Lake.
- **Key Files:** `lakefile.lean`, `lean-toolchain`, `lake-manifest.json`
- **Expected Output:** `Build completed successfully` with zero compiler errors.
- **Pitfalls:** If a file contains `sorry` or unknown identifiers, `lake build` fails immediately; keep `lakefile.lean` roots synchronized with `formal/*.lean`.

### `03.8` — Regenerate Lean 4 Hyperlinked Theorem Atlas & Certified JSON Schema  
**Phase:** `formal` | **Type:** `build`

```bash
python3 scripts/build_lean_docs.py
```

- **Purpose:** Parse all `formal/**/*.lean` modules and refresh `docs/lean_docs/theorems_certified.json` plus static HTML atlas `docs/lean_docs/index.html`.
- **Key Files:** `scripts/build_lean_docs.py`, `docs/lean_docs/theorems_certified.json`, `docs/lean_docs/index.html`
- **Expected Output:** Summary line reporting total modules indexed and certified JSON/HTML output paths.
- **Pitfalls:** Run after adding or modifying any `.lean` file sotheorem browser counts remain accurate.

## Phase 04 (`microkernels`): AVX-512 Physics Microkernels: Correctness, Scalar Reference & Zen 4 Profiling

### `04.1` — Run C++ 46-Section Microkernel Correctness Harness  
**Phase:** `microkernels` | **Type:** `test`

```bash
./tests/test_microkernel_correctness
```

- **Purpose:** Execute property and algebraic identity assertions for all C++ AVX-512 quantum, optical, relativistic, condensed-matter, and Vol XXXIV–XXXVI microkernels.
- **Key Files:** `tests/test_microkernel_correctness.cpp`
- **Expected Output:** `ALL NEW C++ MICROKERNELS PASS 100% BIT-EXACT NUMERICAL VERIFICATION!` with exit code 0.
- **Pitfalls:** Always recompile (step `02.3`) after editing any microkernel header before executing.

### `04.2` — Run Independent Scalar-Reference ULP/rtol Verification (`[50]`–`[61]`, `N=21`)  
**Phase:** `microkernels` | **Type:** `test`

```bash
./tests/test_microkernel_reference
```

- **Purpose:** Validate kernels `[50]`–`[61]` against independent mathematical scalar equations (`rtol=4e-15` algebraic, `1e-13` libm) across both 16 vector lanes and 5 odd scalar tail elements.
- **Key Files:** `tests/test_microkernel_reference.cpp`, `csrc/microkernel/weft_phononic_bandgap_microkernel.h`, `csrc/microkernel/weft_qad_saw_cavity_microkernel.h`, `csrc/microkernel/weft_optomechanical_squeezing_microkernel.h`, `csrc/microkernel/weft_phonon_blockade_microkernel.h`, `csrc/microkernel/weft_ergotropy_work_microkernel.h`, `csrc/microkernel/weft_finite_time_landauer_microkernel.h`, `csrc/microkernel/weft_quantum_refrigerator_microkernel.h`, `csrc/microkernel/weft_thermal_rectification_microkernel.h`, `csrc/microkernel/weft_eth_spectral_fluctuations_microkernel.h`, `csrc/microkernel/weft_mbl_log_entanglement_microkernel.h`, `csrc/microkernel/weft_pxp_quantum_scar_microkernel.h`, `csrc/microkernel/weft_krylov_complexity_microkernel.h`
- **Expected Output:** `OK: kernels [50]-[61] match independent scalar references (rtol 4e-15 / 1e-13 for libm)`.
- **Pitfalls:** Also verifies kernel `[57]` produces distinct lane-varying values (`o1[N-1] > o1[0]`) rather than constant broadcasts.

### `04.3` — Execute All Native C++ Makefile Suites (`make test-cpp`)  
**Phase:** `microkernels` | **Type:** `test`

```bash
make test-cpp
```

- **Purpose:** Compile and run `test_cycle21_kernels`, `test_avx512_recurrent_engine`, `test_microkernel_correctness`, and `test_microkernel_reference`.
- **Key Files:** `Makefile`, `tests/test_cycle21_kernels.cpp`, `tests/test_avx512_recurrent_engine.cpp`
- **Expected Output:** All four C++ native binaries build and exit 0.
- **Pitfalls:** Requires AVX-512F compiler support (`-mavx512f` and `-march=znver4`).

### `04.4` — Run CPU-Pinned Median/IQR Hardware Cycle Profiler (All 61 Kernels)  
**Phase:** `microkernels` | **Type:** `bench`

```bash
./benchmarks/bench_microkernel_cycles | tee results/weft_microkernel_latest_benchmark.txt
```

- **Purpose:** Pin process to a single core (`sched_setaffinity`), warm caches, and collect 1000 RDTSCP samples per kernel across `[1]`–`[61]`, reporting median cycles and IQR.
- **Key Files:** `benchmarks/bench_microkernel_cycles.cpp`, `results/weft_microkernel_latest_benchmark.txt`
- **Expected Output:** Banner showing pinned CPU core, per-kernel median cycles + `[IQR: ...]`, and `All 61 kernels profiled`.
- **Pitfalls:** On Zen 4 systems `rdtscp` quantized counters jump in ~47-cycle ticks on short kernels, so small kernels report median `47` cycles and `IQR: 0` or `47`.

### `04.5` — Run Python AVX-512 VPOPCNTDQ Sub-Bit GEMV Microbenchmark  
**Phase:** `microkernels` | **Type:** `bench`

```bash
uv run python scripts/benchmark_avx512_gemv.py
```

- **Purpose:** Measure Python-bound AVX-512 sub-bit GEMV throughput and verify speedup over dense FP32/INT8 baselines.
- **Key Files:** `scripts/benchmark_avx512_gemv.py`
- **Expected Output:** Printed GOPS / throughput breakdown without runtime extension import errors.
- **Pitfalls:** Verify compiled `.so` extensions (`weft_avx512.so` / `weft_avx512.cpython-312-x86_64-linux-gnu.so`) match the active `.venv` Python ABI.

## Phase 05 (`models`): Sub-Bit (.weft3/.weft4/.weft5/.weft) Conversion, Inspection & Quantization Drift

### `05.1` — Convert Dense `.safetensors` Checkpoint to Sub-Bit / Polytope `.weft` Container  
**Phase:** `models` | **Type:** `template`

```bash
uv run weft convert --input <model.safetensors> --output <model.weft> --quant-mode e8_ldlq --u4-scales
```

- **Purpose:** Run SVD/bitplane or E8/Leech24 lattice quantization (`subbit`, `e8_polytope`, `e8_ldlq`, `leech24_ldlq`, optional `--u4-scales`) and write a 64-byte aligned `.weft` binary container.
- **Key Files:** `weft/cli.py`, `weft/converter.py`, `weft/format.py`
- **Expected Output:** Saved `.weft` container reporting effective BPW and compression duration.
- **Pitfalls:** Template command — replace `<model.safetensors>` and `<model.weft>` with real local paths; pass `--no-verify-checksum` to `weft serve` / `eval_fidelity.py` when skipping SHA-256 verification on trusted local NVMe.

### `05.2` — Inspect Single `.weft` Container or Multi-Shard Model Fleet Directory  
**Phase:** `models` | **Type:** `read-only`

```bash
uv run weft inspect checkpoints/weft5_bitalg/weft2_foundation_5k.weft5 || true; ls -lh checkpoints/weft5_bitalg/
```

- **Purpose:** Print tensor shapes, ranks, effective BPW, and metadata of packed sub-bit checkpoints.
- **Key Files:** `weft/cli.py`, `weft/format.py`, `checkpoints/weft5_bitalg/weft2_foundation_5k.weft5`
- **Expected Output:** Human-readable layer table or container summary (use `.weft` directory/file for `weft inspect`).
- **Pitfalls:** `weft inspect` expects `.weft` v1/v2 `WeftModelContainer` containers or a directory of `*.weft` shards; `.weft3/.weft4/.weft5` raw headers are validated via `tests/test_microkernels.py`.

### `05.3` — Validate WEFT-3/4/5 Container Headers, 64B Alignment & Spectral Certificates  
**Phase:** `models` | **Type:** `test`

```bash
uv run pytest tests/test_microkernels.py -v
```

- **Purpose:** Verify `WEFTMOD\x03`, `WEFTMOD\x04`, and `WEFTMOD\x05` 64-byte headers, 64-byte payload alignment, `< 1.0` spectral operator bounds, C++ correctness, and independent scalar reference tests.
- **Key Files:** `tests/test_microkernels.py`, `checkpoints/weft3_vnni/weft2_foundation_5k.weft3`, `checkpoints/weft4_bf16/weft2_foundation_5k.weft4`, `checkpoints/weft5_bitalg/weft2_foundation_5k.weft5`
- **Expected Output:** All 38 parametrized + C++ checks pass cleanly.
- **Pitfalls:** Requires built `./tests/test_microkernel_correctness` and `./tests/test_microkernel_reference` binaries (step `02.3` / `02.4`).

### `05.4` — Evaluate Sub-Bit Quantization Drift & Cosine Retention  
**Phase:** `models` | **Type:** `test`

```bash
uv run python scripts/evaluate_quantization_drift.py
```

- **Purpose:** Quantify activation cosine similarity retention and weight quantization drift across sub-bit bitplane tiers.
- **Key Files:** `scripts/evaluate_quantization_drift.py`
- **Expected Output:** Drift metrics reported cleanly without exceeding spectral error bounds.
- **Pitfalls:** Check script flags if evaluating an external checkpoint directory.

### `05.5` — Audit Fleet Shards & Registry Parity  
**Phase:** `models` | **Type:** `read-only`

```bash
uv run python scripts/audit_fleet_shards.py && python3 scripts/validate_model_registry.py
```

- **Purpose:** Verify shard alignment, manifest parity, and registry metadata consistency across local model checkpoints.
- **Key Files:** `scripts/audit_fleet_shards.py`, `scripts/validate_model_registry.py`, `FLEET_SHARD_INVENTORY.md`
- **Expected Output:** Zero discrepancy errors across tracked local fleet shards.
- **Pitfalls:** External HDD/NVMe model stores may not be mounted in sandboxed CI environments.

## Phase 06 (`train`): Pretraining, Multi-Scale Distillation, SFT/GRPO Alignment & RLVR

### `06.1` — Inspect Sub-Bit Pretraining Pipeline CLI & Hyperparameters  
**Phase:** `train` | **Type:** `read-only`

```bash
uv run python scripts/run_pretrain_pipeline.py --help
```

- **Purpose:** Inspect dataset, learning rate, sequence length, and checkpoint options for WEFT recurrent pretraining.
- **Key Files:** `scripts/run_pretrain_pipeline.py`, `weft/dataset_fineweb.py`
- **Expected Output:** Help banner printed with exit code 0.
- **Pitfalls:** Full pretraining runs require local tokenized shards and substantial compute time.

### `06.2` — Inspect Multi-Scale Sub-Bit Student Distillation Pipeline  
**Phase:** `train` | **Type:** `read-only`

```bash
uv run python scripts/run_student_distillation.py --help
```

- **Purpose:** Review teacher-student multi-scale KD configuration for compressing dense transformer weights into WEFT sub-bit layers.
- **Key Files:** `scripts/run_student_distillation.py`, `weft/distill_subbit_multiscale.py`
- **Expected Output:** Clean argparse usage output with exit code 0.
- **Pitfalls:** Ensure teacher and student checkpoints fit within available RAM/VRAM before launching distillation.

### `06.3` — Inspect Post-Pretrain SFT & GRPO Alignment Pipeline  
**Phase:** `train` | **Type:** `read-only`

```bash
uv run python scripts/run_post_pretrain_align.py --help
```

- **Purpose:** Inspect supervised fine-tuning and GRPO / RLVR alignment entrypoints.
- **Key Files:** `scripts/run_post_pretrain_align.py`, `scripts/run_overnight_rlvr_pipeline.py`
- **Expected Output:** Help output printed with exit code 0.
- **Pitfalls:** Long overnight runs should never be triggered accidentally inside CI checks.

### `06.4` — Verify Closed-Loop Lean 4 Autoformalization Self-Correction RLVR  
**Phase:** `train` | **Type:** `test`

```bash
uv run pytest tests/test_lean_verifier.py -k "self_correction or strict" -v
```

- **Purpose:** Verify iterative compiler-feedback proof repair (`LeanSelfCorrectionLoop`) and strict `verify_theorem_strict` rejection of `sorryAx` and custom axioms.
- **Key Files:** `tests/test_lean_verifier.py`, `weft/lean_verifier.py`
- **Expected Output:** 2 passed in ~4s.
- **Pitfalls:** Relies on `lean` binary in `$PATH` or `~/.elan/bin/lean`.

## Phase 07 (`serve`): Interactive Chat, FastAPI & Native C++20 Inference + Physics Microservices

### `07.1` — Launch Interactive Terminal Chat over `.weft` Model  
**Phase:** `serve` | **Type:** `template`

```bash
uv run weft chat --model <path/to/model.weft> --device cpu
```

- **Purpose:** Run interactive single-process terminal inference over a `.weft` sub-bit model container.
- **Key Files:** `weft/cli.py`, `weft/chat_cli.py`
- **Expected Output:** Interactive REPL prompt printing generated tokens and tok/s telemetry.
- **Pitfalls:** Template command requiring a `.weft` model path; type `exit` to quit.

### `07.2` — Inspect FastAPI Sub-Bit HTTP Inference Server  
**Phase:** `serve` | **Type:** `read-only`

```bash
uv run python scripts/serve_subbit_http.py --help
```

- **Purpose:** Inspect Python FastAPI/Uvicorn serving flags for HTTP inference endpoints.
- **Key Files:** `scripts/serve_subbit_http.py`, `weft/api_server.py`
- **Expected Output:** Argparse usage output with exit code 0.
- **Pitfalls:** For production zero-copy low-latency serving and AVX-512 physics endpoints, prefer the native C++20 `build/weft-server`.

### `07.3` — Start Native C++20 `build/weft-server` (Daemon Command)  
**Phase:** `serve` | **Type:** `server`

```bash
./build/weft-server checkpoints/weft5_bitalg/weft2_foundation_5k.weft5 8089
```

- **Purpose:** Start native HTTP/SSE socket server binding port 8089 with `mmap` WEFT-5 weights, OpenAI `/v1/chat/completions`, micro-adapter swap, and all `/v1/physics/*` routes.
- **Key Files:** `csrc/cli/weft_server.cpp`, `checkpoints/weft5_bitalg/weft2_foundation_5k.weft5`
- **Expected Output:** `[SERVER] Native C++ Server listening on http://127.0.0.1:8089`.
- **Pitfalls:** Runs indefinitely in foreground; skipped automatically by `weft-cmd run` unless you run step `07.4` self-contained live probe.

### `07.4` — Self-Contained Live Probe of `weft-server` Health, Adapters & Vol XXXIV–XXXVI Physics Endpoints  
**Phase:** `serve` | **Type:** `test`

```bash
python3 -c "import subprocess,time,urllib.request; p=subprocess.Popen(['./build/weft-server','checkpoints/weft5_bitalg/weft2_foundation_5k.weft5','18099'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT); time.sleep(0.3)
try:
  for ep,m in [('/health','GET'),('/v1/physics/optomechanical_squeezing_step','POST'),('/v1/physics/phonon_blockade_step','POST'),('/v1/physics/ergotropy_step','POST'),('/v1/physics/nanoscale_landauer_step','POST'),('/v1/physics/quantum_refrigerator_step','POST'),('/v1/physics/thermal_rectification_step','POST'),('/v1/physics/eth_spectral_step','POST'),('/v1/physics/mbl_entanglement_step','POST'),('/v1/physics/pxp_scar_step','POST'),('/v1/physics/krylov_growth_step','POST')]:
    req=urllib.request.Request('http://127.0.0.1:18099'+ep,method=m,data=b'{}' if m=='POST' else None,headers={'Content-Type':'application/json'} if m=='POST' else {})
    r=urllib.request.urlopen(req,timeout=5); print(ep,r.status,r.read().decode().strip())
finally:
  p.terminate(); p.wait(timeout=3)"
```

- **Purpose:** Spawn ephemeral `build/weft-server` on port 18099, query `/health` + all 10 recent Vol XXXIV–XXXVI `/v1/physics/*` endpoints, verify JSON responses, and terminate cleanly.
- **Key Files:** `csrc/cli/weft_server.cpp`, `checkpoints/weft5_bitalg/weft2_foundation_5k.weft5`
- **Expected Output:** 11 HTTP `200` JSON lines (`status:healthy` / `status:ok`).
- **Pitfalls:** CRITICAL: When using `curl -X POST` against `weft-server`, always pass `-d '{}'` (`Content-Length`) because raw empty POSTs without `Content-Length` wait for EOF or header termination cleanly when data is sent.

## Phase 08 (`test`): Full Pytest, Regression Guardrails & Architecture Verification Tiers

### `08.1` — Run Fast Verification Target (`make test-fast`)  
**Phase:** `test` | **Type:** `test`

```bash
make test-fast
```

- **Purpose:** Execute cached 91-target Lean harness plus `test_lean_verifier.py`, `test_microkernels.py`, and `test_weft_cmd.py` in seconds.
- **Key Files:** `Makefile`, `scripts/verify_all_lean_kernel.sh`, `tests/test_lean_verifier.py`, `tests/test_microkernels.py`, `tests/test_weft_cmd.py`
- **Expected Output:** All targets and pytest suites pass rapidly cleanly.
- **Pitfalls:** Assumes C++ test binaries (`test_microkernel_correctness`, `test_microkernel_reference`) have already been compiled.

### `08.2` — Run Python Core Unit Tests (`make test-unit`)  
**Phase:** `test` | **Type:** `test`

```bash
make test-unit
```

- **Purpose:** Test AVX-512 GEMV, fused SwiGLU activations, and Triton/PyTorch recurrent autograd parity.
- **Key Files:** `Makefile`, `tests/test_avx512_gemv.py`, `tests/test_fused_swiglu_avx512.py`, `tests/test_triton_recurrent_autograd.py`
- **Expected Output:** Pytest exits 0 across all unit tests.
- **Pitfalls:** CUDA-specific Triton tests skip automatically on CPU-only environments.

### `08.3` — Run Regression Guardrails T1–T6 (`make test-regression`)  
**Phase:** `test` | **Type:** `test`

```bash
make test-regression
```

- **Purpose:** Verify packed vs dense numerical equivalence, scaling laws, gating bounds, and structural guardrails.
- **Key Files:** `Makefile`, `tests/test_regression_guardrails.py`, `tests/test_packed_vs_dense.py`, `tests/test_gate_and_scaling.py`
- **Expected Output:** Zero regressions across T1–T6 suites.
- **Pitfalls:** Requires `.venv/bin/pytest` with `torch` and `safetensors` installed.

### `08.4` — Run All Restored Domain Lean Integration Tests (`tests/test_lean_*.py`)  
**Phase:** `test` | **Type:** `test`

```bash
uv run pytest tests/test_lean_*.py -q
```

- **Purpose:** Verify every restored `formal/*.lean` module referenced by `tests/test_lean_*.py` compiles cleanly under `lean` without `sorry`/`axiom` substrings and passes companion tensor simulations.
- **Key Files:** `tests/test_lean_audio_cross_attention.py`, `tests/test_lean_coding_syntax.py`, `tests/test_lean_dimensionality_theorems.py`, `tests/test_lean_verifier.py`
- **Expected Output:** 100% pass across all `test_lean_*.py` modules.
- **Pitfalls:** Never add literal words `sorry` or `axiom` (even inside comments) to these test-referenced `.lean` files.

### `08.5` — Run Neuromodulatory & Biological Simulation Tests  
**Phase:** `test` | **Type:** `test`

```bash
uv run pytest tests/test_basal_forebrain_ach.py tests/test_cnf_escape_locomotion.py tests/test_dorsal_raphe_5ht.py tests/test_lateral_habenula.py tests/test_lc_ne_modulation.py tests/test_neuromodulatory_synthesis.py tests/test_thalamic_reticular_filtering.py tests/test_vta_dopamine_plasticity.py -q
```

- **Purpose:** Validate biophysical neuromodulation Python simulators and their Lean 4 invariant files.
- **Key Files:** `tests/test_basal_forebrain_ach.py`, `tests/test_dorsal_raphe_5ht.py`, `tests/test_vta_dopamine_plasticity.py`
- **Expected Output:** All neuromodulatory test files pass.
- **Pitfalls:** Keep protected `WEFT:PROTECTED` Lean counterparts intact.

### `08.6` — Run WEFT Architecture Benchmark & Gate Runner — Smoke Tier  
**Phase:** `test` | **Type:** `test`

```bash
uv run python run_weft_suite.py --tier smoke --device cpu
```

- **Purpose:** Run all 14 HARD gates (Track A architecture causality/recurrence/parity, Track B converter roundtrip, System hygiene).
- **Key Files:** `run_weft_suite.py`, `weft_suite/tests_arch.py`, `weft_suite/tests_conv.py`, `weft_suite/tests_regress.py`
- **Expected Output:** `SMOKE PASS (tiny CPU, not an empirical claim)` with 0 hard gate failures and `benchmark_results/<run_id>/SUMMARY.md` generated.
- **Pitfalls:** Smoke tier proves structural correctness on CPU only, never empirical perplexity scaling.

### `08.7` — Run WEFT Architecture Suite — Standard Tier (Training & MQAR Sweep)  
**Phase:** `test` | **Type:** `bench`

```bash
uv run python run_weft_suite.py --tier standard --device cpu
```

- **Purpose:** Execute Track A 100-step LM sweep, MQAR recall gate, needle retrieval, and throughput profiling.
- **Key Files:** `run_weft_suite.py`, `weft_suite/tests_bench.py`
- **Expected Output:** `STANDARD TIER PASSED` (or `STANDARD PASS (DIRTY TREE)` if uncommitted changes exist).
- **Pitfalls:** Takes noticeably longer on CPU than `--tier smoke`; switch to `--device cuda` when GPU is attached.

## Phase 09 (`bench`): Speculative Decoding, Triton Kernels & GEMM Throughput Benchmarks

### `09.1` — Benchmark Asymmetric Tree vs Linear Speculative Decoding  
**Phase:** `bench` | **Type:** `bench`

```bash
uv run python scripts/benchmark_tree_vs_linear_speculation.py
```

- **Purpose:** Compare speculative verification acceptance depth and throughput between flat chains and tree drafts.
- **Key Files:** `scripts/benchmark_tree_vs_linear_speculation.py`, `weft/asymmetric_speculator.py`
- **Expected Output:** Acceptance length and latency summary printed.
- **Pitfalls:** Verify draft/target tensor dimensions match selected CPU/GPU device.

### `09.2` — Run Triton 3.9 Biophysical Microkernel Benchmarks  
**Phase:** `bench` | **Type:** `bench`

```bash
make bench-triton
```

- **Purpose:** Profile Triton GPU biophysical kernels (skips or runs host fallback when no CUDA GPU is active).
- **Key Files:** `Makefile`, `scripts/bench_triton_biophysical.py`
- **Expected Output:** Kernel timing breakdown printed cleanly.
- **Pitfalls:** Requires NVIDIA CUDA + Triton on GPU hosts; inspect output before assuming GPU timing.

### `09.3` — Profile Triton SRAM & Hopper/Blackwell TMA Readiness  
**Phase:** `bench` | **Type:** `bench`

```bash
make profile-triton-sram
```

- **Purpose:** Analyze shared memory footprint, bank conflict patterns, and SM90/SM100 TMA tensor descriptor readiness.
- **Key Files:** `Makefile`, `scripts/profile_triton_sram.py`
- **Expected Output:** SRAM allocation metrics without shared memory overflow.
- **Pitfalls:** Static analysis / autotuner config verification.

### `09.4` — Run WEFT GEMM Throughput Matrix Benchmark  
**Phase:** `bench` | **Type:** `bench`

```bash
uv run python benchmarks/benchmark_weft_gemm_throughput.py
```

- **Purpose:** Measure GEMM throughput across bitplane and dense baselines used by `make verify-all-tomes`.
- **Key Files:** `benchmarks/benchmark_weft_gemm_throughput.py`
- **Expected Output:** TFLOPS / GOPS table printed cleanly.
- **Pitfalls:** Close heavy background processes for low-variance timings.

### `09.5` — Benchmark 4L-1024 Decode Throughput (`subbit` / `e8_ldlq` / `leech24_ldlq`)  
**Phase:** `bench` | **Type:** `bench`

```bash
uv run python scripts/bench_decode.py --tokens 32
```

- **Purpose:** Measure end-to-end token generation throughput (`tok/s`, `ms/tok`) on CUDA (`CUDAGraph` + static KV-cache) or CPU.
- **Key Files:** `scripts/bench_decode.py`, `weft/serve_any.py`
- **Expected Output:** JSON summary reporting `tok_per_s` and `ms_per_tok` for each quantization mode.
- **Pitfalls:** Pass `--device cpu` to benchmark AVX-512 / PyTorch CPU decode explicitly.

## Phase 10 (`docs`): Manuscript Audits, KaTeX Linting, Offline HTML Reader & Monograph Exports

### `10.1` — Audit 95 Technical Reports (`docs/PAPERS_REVISED` Scientific Gates)  
**Phase:** `docs` | **Type:** `read-only`

```bash
python3 scripts/audit_manuscripts.py
```

- **Purpose:** Verify Tables 1 & 2, Target anchors, Figure 1 & 2 files, Discussion, 25 references, and required metadata headers across PAPER_142..236.
- **Key Files:** `scripts/audit_manuscripts.py`
- **Expected Output:** `CI Audit PASSED: 100% of 95 papers (95 manuscripts) passed all 8 scientific gates.`
- **Pitfalls:** Scoped to `docs/PAPERS_REVISED/PAPER_*.md`; Volumes I–XXXVI in `docs/papers_nicholas_mynhardt/` follow `SCIENTIFIC_THINKING_CANON.md`.

### `10.2` — Lint Markdown Structure, Balanced Math (`$` / `$$`) & Relative Links  
**Phase:** `docs` | **Type:** `read-only`

```bash
python3 scripts/lint_manuscripts.py
```

- **Purpose:** Detect unclosed code fences, unbalanced KaTeX delimiters, and broken relative markdown links across active corpus.
- **Key Files:** `scripts/lint_manuscripts.py`, `docs/papers_nicholas_mynhardt/SCIENTIFIC_THINKING_CANON.md`
- **Expected Output:** Clean lint summary with zero fatal formatting issues.
- **Pitfalls:** Keep inline `$` balanced per line or escape literal currency `$` as `\$`.

### `10.3` — Validate Master BibTeX Citations & Formal Lean Manuscript Hyperlinks  
**Phase:** `docs` | **Type:** `read-only`

```bash
python3 scripts/validate_bibtex_citations.py && python3 scripts/validate_lean_hyperlinks.py
```

- **Purpose:** Ensure deduplicated bibliography keys and Lean anchor links resolve to existing formal files.
- **Key Files:** `scripts/validate_bibtex_citations.py`, `scripts/validate_lean_hyperlinks.py`
- **Expected Output:** Zero missing bibliography or Lean target links.
- **Pitfalls:** Re-run after adding or renaming any chapter or Lean target module.

### `10.4` — Full-Text Corpus Search Across WEFT Research Archive  
**Phase:** `docs` | **Type:** `read-only`

```bash
python3 tools/weft_corpus_search.py "krylov"
```

- **Purpose:** Search across manuscripts, Lean proofs, and index metadata for any keyword, theorem, or physical model.
- **Key Files:** `tools/weft_corpus_search.py`
- **Expected Output:** Ranked matching file snippets printed cleanly.
- **Pitfalls:** Quote multi-word search phrases.

### `10.5` — Rebuild Single-File Offline Standalone HTML Reader (`dist/weft_reader.standalone.html`)  
**Phase:** `docs` | **Type:** `build`

```bash
python3 scripts/build_standalone_reader.py
```

- **Purpose:** Inline SVG figures, styles, and search index JSON into a zero-dependency standalone ~21 MB HTML viewer.
- **Key Files:** `scripts/build_standalone_reader.py`, `docs/reader/index.html`, `docs/reader/search_index.json`
- **Expected Output:** `Generated .../dist/weft_reader.standalone.html (21.xx MB)`.
- **Pitfalls:** `dist/` is gitignored; regenerate locally whenever reader JSON/SVGs change.

### `10.6` — Rebuild Co-Citation D3 Network Graph  
**Phase:** `docs` | **Type:** `build`

```bash
make citation-graph
```

- **Purpose:** Update interactive citation network JSON/visualization assets.
- **Key Files:** `Makefile`, `scripts/build_citation_graph.py`
- **Expected Output:** Clean graph export with exit code 0.
- **Pitfalls:** Run `validate-bibtex` beforehand to avoid dangling nodes.

### `10.7` — Export Individual PDFs, Bind Monograph Volume IV & Package Wolfram Paclet  
**Phase:** `docs` | **Type:** `build`

```bash
make paclet && echo 'Optional heavy PDF export: make export-pdfs && make bind-monograph'
```

- **Purpose:** Bundle `dist/WEFT-4.0.0.paclet` immediately; invokes optional full LaTeX/PDF monograph export on demand.
- **Key Files:** `Makefile`, `scripts/export_manuscript_pdf.py`, `scripts/bind_monograph_volume4.py`, `wolfram/Paclet/WEFT/Kernel/WEFT.wl`
- **Expected Output:** Updated `.paclet` archive in `dist/`.
- **Pitfalls:** `make export-pdfs` compiles 95 PDFs using 12 workers; run directly only when publishing full PDF kits.

## Phase 11 (`new-domain`): End-to-End Recipe: Adding a New WEFT Canon Volume/Chapter + Formal + Kernel + API

### `11.1` — Step 1 — Author Chapter Manuscript Strictly Under `SCIENTIFIC_THINKING_CANON.md`  
**Phase:** `new-domain` | **Type:** `template`

```bash
cat docs/papers_nicholas_mynhardt/SCIENTIFIC_THINKING_CANON.md | sed -n '1,120p'
```

- **Purpose:** Write Stage 1 (Paradox) -> Stage 2 (Heuristics) -> Stage 3 (Math Deduction) -> Stage 4 (Bottlenecks) -> Stage 5 (Verified Invariants + exact theorem anchors) with honest `Working draft` status header.
- **Key Files:** `docs/papers_nicholas_mynhardt/SCIENTIFIC_THINKING_CANON.md`
- **Expected Output:** Manuscript markdown saved in `docs/papers_nicholas_mynhardt/volume_<num>_<slug>/<nn>_<TITLE>.md`.
- **Pitfalls:** Never label unreviewed physics claims as `Certified Rigorous`; anchor only exact Lean theorem names you actually proved.

### `11.2` — Step 2 — Write `WEFT:PROTECTED` Mathlib ℝ Module (`formal/<Domain>Invariants.lean`)  
**Phase:** `new-domain` | **Type:** `template`

```bash
python3 scripts/check_lean_axioms.py formal/<Domain>Invariants.lean && echo 'Add stem to lakefile.lean + verify_all_lean_kernel.sh'
```

- **Purpose:** Begin file with `-- WEFT:PROTECTED`, `import Mathlib`, derive physical inequalities from hypotheses over `ℝ`/`ℕ` (never put conclusions in `structure` fields!), check `#print axioms <= {propext, Classical.choice, Quot.sound}` and zero linter warnings.
- **Key Files:** `scripts/check_lean_axioms.py`, `lakefile.lean`
- **Expected Output:** `OK formal/<Domain>Invariants.lean: K decls, axioms <= std` and `lake build <Domain>Invariants` clean.
- **Pitfalls:** Avoid `sorry` and `axiom` everywhere (including comments if referenced by tests), and register the module stem in both `lakefile.lean` and `scripts/verify_all_lean_kernel.sh`.

### `11.3` — Step 3 — Implement AVX-512 C++ Microkernel (`csrc/microkernel/weft_<domain>_microkernel.h`)  
**Phase:** `new-domain` | **Type:** `template`

```bash
ls -1 csrc/microkernel/weft_*.h | wc -l && head -n 40 csrc/microkernel/weft_krylov_complexity_microkernel.h
```

- **Purpose:** Vectorize the domain equation over 8-lane `zmm` (`_mm512_*_pd`), ensure per-lane inputs map cleanly to per-lane outputs (no constant broadcast), clamp physical domains, and provide a matching scalar epilogue tail.
- **Key Files:** `csrc/microkernel/weft_krylov_complexity_microkernel.h`, `csrc/microkernel/weft_pxp_quantum_scar_microkernel.h`
- **Expected Output:** Header-only `WEFT_INLINE` function in `namespace weft::microkernel`.
- **Pitfalls:** Clamp domain denominators/arguments identically in SIMD body and scalar epilogue.

### `11.4` — Step 4 — Add Invariant & Independent Scalar Reference Tests (`N=21`)  
**Phase:** `new-domain` | **Type:** `template`

```bash
tail -n 35 tests/test_microkernel_reference.cpp && tail -n 35 tests/test_microkernel_correctness.cpp
```

- **Purpose:** Add boundary/conservation checks to `test_microkernel_correctness.cpp` and add an independent equation-based scalar comparison (`N=21`, `rtol <= 4e-15` / `1e-13` libm) in `test_microkernel_reference.cpp`.
- **Key Files:** `tests/test_microkernel_reference.cpp`, `tests/test_microkernel_correctness.cpp`
- **Expected Output:** Both binaries compile cleanly and pass with zero mismatches.
- **Pitfalls:** Write the scalar reference directly from the mathematical model equation — never call the kernel's own scalar helper.

### `11.5` — Step 5 — Wire `[idx]` into CPU-Pinned Median/IQR Benchmark (`bench_microkernel_cycles.cpp`)  
**Phase:** `new-domain` | **Type:** `template`

```bash
tail -n 45 benchmarks/bench_microkernel_cycles.cpp
```

- **Purpose:** Add `#include`, `WARMUP=100`, `RUNS=1000`, `CycleStats`, increment total count banner, recompile `-O3 -march=znver4`, and pipe output to `results/weft_microkernel_latest_benchmark.txt`.
- **Key Files:** `benchmarks/bench_microkernel_cycles.cpp`
- **Expected Output:** Pinned Zen 4 median cycles and `[IQR: ...]` line appended.
- **Pitfalls:** Keep `volatile` consumer load inside timing loop so GCC does not dead-code-eliminate the microkernel.

### `11.6` — Step 6 — Expose HTTP Microservice Route in `csrc/cli/weft_server.cpp` & Live-Probe  
**Phase:** `new-domain` | **Type:** `template`

```bash
grep -n 'POST /v1/physics/' csrc/cli/weft_server.cpp | tail -n 12
```

- **Purpose:** Include header, add `POST /v1/physics/<endpoint>`, recompile `build/weft-server`, launch ephemerally, and confirm HTTP `200` JSON response.
- **Key Files:** `csrc/cli/weft_server.cpp`
- **Expected Output:** Clean C++20 build and `{"status":"ok",...}` HTTP response.
- **Pitfalls:** Test POST routes with non-empty JSON body `-d '{}'` when using `curl`.

### `11.7` — Step 7 — Update Target Lists & Synchronize Docs/Reader Artifacts  
**Phase:** `new-domain` | **Type:** `template`

```bash
grep -n 'TARGET_FILES' -A 5 scripts/verify_all_lean_kernel.sh && grep -n 'All .* targets' tests/test_lean_verifier.py
```

- **Purpose:** Update `TARGET_FILES` count in `verify_all_lean_kernel.sh`, assertion in `tests/test_lean_verifier.py`, rebuild `theorems_certified.json` and `dist/weft_reader.standalone.html`.
- **Key Files:** `scripts/verify_all_lean_kernel.sh`, `tests/test_lean_verifier.py`, `scripts/build_lean_docs.py`, `scripts/build_standalone_reader.py`
- **Expected Output:** All target counts match 1:1 across CI scripts and pytest assertions.
- **Pitfalls:** Don't forget to match `test_lean_verifier.py`'s exact expected target total string.

### `11.8` — Step 8 — Run `fast-verify` + Cold Lean Cache Check & Audit Chapter Anchor Links  
**Phase:** `new-domain` | **Type:** `template`

```bash
./weft-cmd run fast-verify && bash scripts/verify_all_lean_kernel.sh --no-cache
```

- **Purpose:** Close all Lean, C++, reference, and Python regression gates after domain additions.
- **Key Files:** `scripts/run_lean_kernel_harness.py`, `tests/test_weft_cmd.py`
- **Expected Output:** Zero failures across every gate before local staging/commit.
- **Pitfalls:** Verify working tree cleanliness and `git status` — never push remotely.

## Phase 12 (`release`): Vector/BOM Audits, QA Gatekeeper, Checksums & Local Bundle Packaging

### `12.1` — Audit Vector SVG Fidelity (`verify_vector_fidelity.py`)  
**Phase:** `release` | **Type:** `read-only`

```bash
python3 scripts/verify_vector_fidelity.py
```

- **Purpose:** Check XML validity, bounding boxes, and vector asset integrity across publication figures.
- **Key Files:** `scripts/verify_vector_fidelity.py`
- **Expected Output:** Zero malformed or missing SVG assets.
- **Pitfalls:** Regenerate any broken SVG figures before packaging standalone HTML.

### `12.2` — Verify Hardware Energy & Compute BOM Specifications (`verify_hardware_boms.py`)  
**Phase:** `release` | **Type:** `read-only`

```bash
python3 scripts/verify_hardware_boms.py
```

- **Purpose:** Validate Stratum hardware bill-of-materials energy and compute tables.
- **Key Files:** `scripts/verify_hardware_boms.py`
- **Expected Output:** BOM verification passes cleanly.
- **Pitfalls:** Ensure all BOM manifests exist locally.

### `12.3` — Execute Master QA Gatekeeper in CI Mode (`scripts/verify_fast_gate.sh --ci`)  
**Phase:** `release` | **Type:** `test`

```bash
bash scripts/verify_fast_gate.sh --ci
```

- **Purpose:** Run sandbox-safe fast QA checks (unit tests, `lake build FormalSuite`, native server check if built).
- **Key Files:** `scripts/verify_fast_gate.sh`
- **Expected Output:** Clean completion banner (note: `--ci` explicitly skips host large-model checks).
- **Pitfalls:** Report `--ci` skips explicitly when stating gate coverage; full non-CI mode requires `/run/media/akarta/AI/models/`.

### `12.4` — Sign Local Release Artifacts (SHA-256 / SHA-512 Checksums)  
**Phase:** `release` | **Type:** `build`

```bash
python3 scripts/sign_release_artifacts.py
```

- **Purpose:** Update cryptographic checksum manifests for reproducible offline distribution verification.
- **Key Files:** `scripts/sign_release_artifacts.py`, `RELEASE_CHECKSUMS.sha256`
- **Expected Output:** Updated `RELEASE_CHECKSUMS.sha256`.
- **Pitfalls:** Only sign after all build, proof, and reader steps complete.

### `12.5` — Package Offline Academic Submission Bundle (Air-Gapped Local Only)  
**Phase:** `release` | **Type:** `build`

```bash
python3 scripts/package_distribution_bundle.py
```

- **Purpose:** Create self-contained local distribution kit in `releases/` (zero remote upload / zero `git push`).
- **Key Files:** `scripts/package_distribution_bundle.py`
- **Expected Output:** Packaged archive verified cleanly under `releases/`.
- **Pitfalls:** Strict air-gap mandate: never run `git push` or external network syncs.

