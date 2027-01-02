# Volume XLI, Chapter 2: Empirical `gpt2` Polytope Fidelity and CLI Parity

## 1. Unified Polytope Accounting & Fidelity Metrics
`UniversalSubBitModel.summary()` and `weft/eval_fidelity.py` require `bits_per_weight()` on every quantized module. Adding `bits_per_weight()` to `IncoherentE8Linear`, `E8Codebook1BPWLinear`, `IncoherentE8_1BPWLinear`, `Leech24PolytopeLinear`, and `IncoherentLeech24Linear` enables uniform model-wide bit-rate accounting alongside `sqnr_db`, `relative_frobenius_error`, and `cosine_similarity` in `evaluate_layer_reconstruction`.

## 2. CLI & Evaluation Pipeline Parity
- `weft/cli.py` (`inspect_model`, `benchmark_model`, `evaluate_model`) now handles `container.e8_layers` (`e8`, `e8_1bpw`, `leech24`) with `packed_runtime=True`.
- `scripts/eval_hf_subbit_quality.py` adds `e8_1bpw_ldlq` and `leech24_incoherent` presets plus next-token KL divergence and cross-entropy perplexity (`PPL`) reporting.

## 3. Empirical `gpt2` Baseline (`num_shells=2`, SmoothQuant)
On the 5-prompt `gpt2` benchmark (`docs/HF_SUBBIT_QUALITY_REPORT.md`):
- `e8_1bpw_ldlq` (`num_shells=2`): avg logit cosine similarity `0.9999`, top-1 match `40.0%`.
- `leech24_incoherent` (`num_shells=2`): avg logit cosine similarity `1.0000`, top-1 match `80.0%`.
