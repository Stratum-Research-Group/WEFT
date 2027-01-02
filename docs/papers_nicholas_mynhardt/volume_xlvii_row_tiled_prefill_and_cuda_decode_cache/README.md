# Volume XLVII: Row-Tiled Triton Prefill, Templatized AVX-512 & CUDA Dense Decode Caching

**Paper #23:** [ROW_TILED_PREFILL_TEMPLATIZED_AVX512_AND_DENSE_CUDA_CACHE.md](../../papers/ROW_TILED_PREFILL_TEMPLATIZED_AVX512_AND_DENSE_CUDA_CACHE.md)

## Scope
1. Proxy-isolated localhost test client in `tests/test_tokenizer_cpp.py::test_server_text_and_chat`.
2. `if constexpr` templatization of `e8_polytope_packed4_scaled_forward_impl<SCALE_MODE>` in `csrc/avx512/e8_polytope_avx512.h`.
3. `BLOCK_B=16, BLOCK_M=16` row-tiled `batch > 1` Triton prefill kernels in `weft/e8_polytope.py` and `weft/leech_polytope.py`.
4. `UniversalSubBitModel.to()` dense tensor migration, layer spec caching, `lm_head` transpose caching, RoPE `inv_freq` caching, and `seq_len == 1` mask skip in `weft/serve_any.py` (`4L-1024` CUDA decode: `26.26 -> 114.47 tok/s`, `4.36x`).
5. `verify_checksum=False` / `--no-verify-checksum` in `weft/eval_fidelity.py` and `scripts/weft_cmd.py` + `docs/WEFT_STEP_BY_STEP_PLAYBOOK.md` sync.
