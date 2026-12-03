#!/usr/bin/env python3
"""
scripts/bench_decode.py
=======================
Reproducible synthetic 4L-1024 decode throughput benchmark for WEFT
(`subbit`, `e8_ldlq`, `leech24_ldlq`) on CUDA (CUDAGraph) or CPU.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import torch
import transformers

from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel


def bench_mode(quant_mode: str, device: str, max_new_tokens: int, prompt_len: int = 64, hidden: int = 1024, layers: int = 4) -> dict:
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=32000,
        hidden_size=hidden,
        intermediate_size=int(hidden * 2.75),
        num_hidden_layers=layers,
        num_attention_heads=16,
        num_key_value_heads=4,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    hf = transformers.LlamaForCausalLM(cfg).eval()
    with tempfile.TemporaryDirectory() as td:
        p = f"{td}/{quant_mode}.weft"
        convert_model_to_weft(
            {k: v.detach().clone() for k, v in hf.state_dict().items()},
            cfg.to_dict(),
            p,
            quant_mode=quant_mode,
        )
        m = UniversalSubBitModel([p], packed_runtime=True, verify_checksum=False).to(device)
        ids = torch.tensor([[1, 2, 3, 4]], device=device)
        use_cg = device.startswith("cuda")
        _ = m.generate(ids, max_new_tokens=max_new_tokens, use_cuda_graph=use_cg)
        if use_cg:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = m.generate(ids, max_new_tokens=max_new_tokens, use_cuda_graph=use_cg)
        if use_cg:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        p_ids = torch.randint(0, 32000, (1, prompt_len), device=device)
        with torch.inference_mode():
            _ = m.forward(p_ids, kv_cache=None, last_only=True)
            if use_cg:
                torch.cuda.synchronize()
            tp0 = time.perf_counter()
            _ = m.forward(p_ids, kv_cache=None, last_only=True)
            if use_cg:
                torch.cuda.synchronize()
            dt_pf = time.perf_counter() - tp0
    return {
        "quant_mode": quant_mode,
        "device": device,
        "layers": layers,
        "hidden": hidden,
        "tokens": max_new_tokens,
        "tok_per_s": round(max_new_tokens / dt, 2),
        "ms_per_tok": round((dt * 1000.0) / max_new_tokens, 2),
        "prefill_len": prompt_len,
        "prefill_tok_per_s": round(prompt_len / dt_pf, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark WEFT 4L-1024 decode & prefill throughput.")
    parser.add_argument("--modes", nargs="+", default=["subbit", "e8_ldlq", "e8_1bpw_ldlq", "leech24_ldlq"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--prompt-len", type=int, default=64)
    args = parser.parse_args()
    results = [bench_mode(qm, args.device, args.tokens, prompt_len=args.prompt_len) for qm in args.modes]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
