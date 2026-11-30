# O11 option B: C++ layer loop in weft-server (plan and status)

Step 1 (this batch, done): `csrc/cli/weft_layer_forward.h` is a C++ transformer forward that mirrors
`weft/serve_any.py` (RMSNorm incl. Gemma 1+w, q/k norm, RoPE rotate-half, causal GQA with KV cache,
SwiGLU/GeGLU, Gemma four-norm layout, tied lm_head). Weights sit behind a `Linear` interface; step 1 uses
`DenseLinear` (fp32, AVX-512 FMA when built with it). `csrc/cli/weft_layer_dump.cpp` checks every stage against the
Python dumps (bundle from `scripts/export_layer_bundle.py`). It does NOT yet call the existing sub-bit gemv kernels
or weft-server.

Step 2: `SubbitLinear : Linear` wrapping csrc/avx512 subbit gemv on the factors read straight from the .weft
container (C++ reader for the container; format is defined in weft/format.py). Check: same dump harness, with the
Python side dumping from the factorized layers (tolerance set by kernel quantisation of activations, measured).
Step 3: weft-server calls forward() for /v1/completions with greedy sampling, using ids sent by the client.
Step 4: tokenizer, see below. Step 5: batching/threads, sampling, streaming, then speed work.

Tokenizer plan: do not hand-write BPE first. (a) Interim: client or the existing Python worker tokenises and sends
`prompt_ids` to weft-server; (b) export tokenizer.json from the HF tokenizer into the .weft metadata or a sidecar;
(c) C++ reads tokenizer.json (vocab, merges, byte-level pre-tokenizer regex, special tokens, chat template rendered
by a fixed per-family template string). csrc/include/bpe_trie.h exists and should be evaluated for step (c).
Verify by encoding a fixed corpus in Python and C++ and requiring identical id lists before any text claim.

Not covered anywhere yet: Gemma sliding window, logit soft-capping, Gemma-4 per-layer inputs, MoE/MLA.
