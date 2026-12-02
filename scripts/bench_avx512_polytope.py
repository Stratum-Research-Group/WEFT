#!/usr/bin/env python3
"""
CPU batch=1 GEMV latency benchmark for IncoherentE8Linear and Leech24PolytopeLinear
with compiled AVX-512 shared libraries.
"""
import time
import torch

from weft.e8_polytope import quantize_linear_e8_incoherent, try_load_incoherent_e8_avx512_lib
from weft.leech_polytope import quantize_linear_leech24, try_load_leech24_avx512_lib


def bench_layer(layer, x, iters: int = 200) -> float:
    with torch.no_grad():
        for _ in range(10):
            _ = layer(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = layer(x)
        return ((time.perf_counter() - t0) / iters) * 1000.0


if __name__ == "__main__":
    torch.manual_seed(0)
    in_f, out_f = 768, 768
    W = torch.randn(out_f, in_f)
    x = torch.randn(1, in_f)

    e8 = quantize_linear_e8_incoherent(W)
    e8_sq = quantize_linear_e8_incoherent(W)
    e8_sq.smooth_scales = torch.ones(in_f)
    e8_2s = quantize_linear_e8_incoherent(W, num_shells=2)
    l24 = quantize_linear_leech24(W)

    e8_loaded = try_load_incoherent_e8_avx512_lib() is not None
    l24_loaded = try_load_leech24_avx512_lib() is not None

    ms_e8 = bench_layer(e8, x)
    ms_e8_sq = bench_layer(e8_sq, x)
    ms_e8_2s = bench_layer(e8_2s, x)
    ms_l24 = bench_layer(l24, x)
    print(f"IncoherentE8Linear (AVX-512={e8_loaded}): {ms_e8:.3f} ms/iter (768x768)")
    print(f"IncoherentE8Linear+SmoothQuant (AVX-512={e8_loaded}): {ms_e8_sq:.3f} ms/iter (768x768)")
    print(f"IncoherentE8Linear-2Shell (AVX-512={e8_loaded}): {ms_e8_2s:.3f} ms/iter (768x768)")
    print(f"Leech24PolytopeLinear (AVX-512={l24_loaded}): {ms_l24:.3f} ms/iter (768x768)")
