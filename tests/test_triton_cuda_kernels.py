"""
tests/test_triton_cuda_kernels.py
=================================
Regression tests for Triton CUDA kernels (WeftSubBitLinear bitboard GEMV/GEMM,
E8/Leech24 batch>1 tl.dot prefill, RMSNorm, SwiGLU/GeGLU, i4_embed),
UniversalSubBitModel.generate(use_cuda_graph=True) parity, and
eval_fidelity.evaluate_model_health(..., verify_checksum=False).
"""

import pytest
import torch
import torch.nn.functional as F
import transformers

from weft.converter import convert_model_to_weft
from weft.eval_fidelity import evaluate_model_health
from weft.format import WeftSubBitLinear
from weft.serve_any import (
    UniversalSubBitModel,
    _try_triton_gated_mlp,
    _try_triton_i4_embed,
    _try_triton_residual_rms_norm,
    _try_triton_rms_norm,
)

try:
    import triton  # noqa: F401
    _HAS_CUDA_TRITON = torch.cuda.is_available()
except Exception:
    _HAS_CUDA_TRITON = False

requires_cuda_triton = pytest.mark.skipif(
    not _HAS_CUDA_TRITON,
    reason="CUDA + Triton required",
)


@requires_cuda_triton
@pytest.mark.parametrize("rank", [32, 64, 96])
def test_subbit_linear_triton_parity(rank: int):
    torch.manual_seed(0)
    m = WeftSubBitLinear(128, 96, rank=rank, num_paths=2, bias=True)
    x1 = torch.randn(1, 128)
    x19 = torch.randn(19, 128)
    y1_cpu = m(x1)
    y19_cpu = m(x19)
    m_gpu = m.to("cuda")
    y1_gpu = m_gpu(x1.cuda()).cpu()
    y19_gpu = m_gpu(x19.cuda()).cpu()
    assert (y1_cpu - y1_gpu).abs().max().item() < 1e-3
    assert (y19_cpu - y19_gpu).abs().max().item() < 1e-3


@requires_cuda_triton
@pytest.mark.parametrize("u4", [False, True])
def test_e8_and_leech24_batched_triton_parity(u4: bool):
    from weft.e8_polytope import _try_triton_e8_1bpw_gemv, _try_triton_e8_packed_gemv
    from weft.leech_polytope import _try_triton_leech24_packed_gemm

    torch.manual_seed(0)
    dev = "cuda"
    M, K = 48, 64
    nb = K // 8
    ng = (nb + 7) // 8
    x = torch.randn(19, K, device=dev, dtype=torch.float32)
    sh = torch.randn(M, device=dev, dtype=torch.float32)
    sg = torch.randn(K, device=dev, dtype=torch.float32)
    ss = torch.rand(M, ng, device=dev, dtype=torch.float32) + 0.1
    r_idx = torch.randint(0, 240, (M, nb), device=dev, dtype=torch.uint8)
    p_u8 = torch.randint(0, 256, (M, nb * 4), device=dev, dtype=torch.uint8)
    bs_cols = (nb + 1) // 2 if u4 else nb
    bs = torch.randint(0, 256, (M, bs_cols), device=dev, dtype=torch.uint8)

    y_1b = _try_triton_e8_1bpw_gemv(x, r_idx, bs, ss, sh, sg, None, M, K, nb, u4_scales=u4)
    y_1s = torch.cat(
        [_try_triton_e8_1bpw_gemv(x[i:i + 1], r_idx, bs, ss, sh, sg, None, M, K, nb, u4_scales=u4) for i in range(19)],
        dim=0,
    )
    assert (y_1b - y_1s).abs().max().item() < 1e-4

    y_pb = _try_triton_e8_packed_gemv(x, p_u8, bs, sh, sg, None, M, K, nb, super_scale=ss, u4_scales=u4)
    y_ps = torch.cat(
        [_try_triton_e8_packed_gemv(x[i:i + 1], p_u8, bs, sh, sg, None, M, K, nb, super_scale=ss, u4_scales=u4) for i in range(19)],
        dim=0,
    )
    assert (y_pb - y_ps).abs().max().item() < 1e-4

    K3 = 72
    nb3 = K3 // 24
    ng3 = (nb3 + 7) // 8
    x3 = torch.randn(19, K3, device=dev, dtype=torch.float32)
    sg3 = torch.randn(K3, device=dev, dtype=torch.float32)
    ss3 = torch.rand(M, ng3, device=dev, dtype=torch.float32) + 0.1
    p3 = torch.randint(0, 256, (M, nb3 * 12), device=dev, dtype=torch.uint8)
    bs_cols3 = (nb3 + 1) // 2 if u4 else nb3
    bs3 = torch.randint(0, 256, (M, bs_cols3), device=dev, dtype=torch.uint8)
    y_l24b = _try_triton_leech24_packed_gemm(x3, p3, bs3, sh, sg3, None, M, K3, nb3, super_scale=ss3, u4_scales=u4)
    y_l24s = torch.cat(
        [_try_triton_leech24_packed_gemm(x3[i:i + 1], p3, bs3, sh, sg3, None, M, K3, nb3, super_scale=ss3, u4_scales=u4) for i in range(19)],
        dim=0,
    )
    assert (y_l24b - y_l24s).abs().max().item() < 1e-4


@requires_cuda_triton
def test_triton_rmsnorm_gated_mlp_and_i4_embed():
    torch.manual_seed(0)
    x = torch.randn(4, 256, device="cuda")
    w = torch.randn(256, device="cuda")
    y_t = _try_triton_rms_norm(x, w, 1e-5, 1.0)
    y_r = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * (w + 1.0)
    assert (y_t - y_r).abs().max().item() < 1e-5

    g = torch.randn(4, 512, device="cuda")
    u = torch.randn(4, 512, device="cuda")
    assert (_try_triton_gated_mlp(g, u, False) - F.silu(g) * u).abs().max().item() < 1e-5
    assert (_try_triton_gated_mlp(g, u, True) - F.gelu(g, approximate="tanh") * u).abs().max().item() < 1e-4

    ids = torch.tensor([[1, 5, 2]], device="cuda")
    emb = torch.randint(0, 256, (10, 32), dtype=torch.uint8, device="cuda")
    sc = torch.rand(10, 1, device="cuda")
    yt = _try_triton_i4_embed(ids, emb, sc, 64, 1.5)
    lo = ((emb[ids] & 0x0F).to(torch.int8) << 4) >> 4
    hi = (((emb[ids] >> 4) & 0x0F).to(torch.int8) << 4) >> 4
    yr = (torch.stack([lo, hi], dim=-1).reshape(1, 3, 64).float() * sc[ids]) * 1.5
    assert (yt - yr).abs().max().item() < 1e-6


@requires_cuda_triton
def test_serve_any_cudagraph_parity(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    hf = transformers.LlamaForCausalLM(cfg).eval()
    p = str(tmp_path / "m.weft")
    convert_model_to_weft(
        {k: v.detach().clone() for k, v in hf.state_dict().items()},
        cfg.to_dict(),
        p,
        quant_mode="e8_ldlq",
    )
    m = UniversalSubBitModel([p], packed_runtime=True, verify_checksum=False).to("cuda")
    ids = torch.tensor([[1, 2, 3, 4]], device="cuda")
    out_eager = m.generate(ids, max_new_tokens=10, use_cuda_graph=False)
    out_graph = m.generate(ids, max_new_tokens=10, use_cuda_graph=True)
    assert torch.equal(out_eager, out_graph)
    # Second call with a different prompt length must reuse the cached CUDA Graph cleanly
    ids2 = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], device="cuda")
    out_eager2 = m.generate(ids2, max_new_tokens=10, use_cuda_graph=False)
    out_graph2 = m.generate(ids2, max_new_tokens=10, use_cuda_graph=True)
    assert torch.equal(out_eager2, out_graph2)
    assert len(m._cuda_graph_cache) == 1

    # Verify last_only=True matches full prefill logits[:, -1:, :]
    logits_full, _ = m.forward(ids2, kv_cache=None, last_only=False)
    logits_last, _ = m.forward(ids2, kv_cache=None, last_only=True)
    assert logits_last.shape == (1, 1, 128)
    assert torch.allclose(logits_full[:, -1:, :], logits_last, atol=1e-4)


@requires_cuda_triton
def test_leech24_chunked_nearest_golay():
    from weft.leech_polytope import nearest_golay_leech24

    torch.manual_seed(0)
    x = torch.randn(4500, 24, device="cuda")
    q_chunked = nearest_golay_leech24(x)
    q_small = torch.cat([nearest_golay_leech24(x[:2250]), nearest_golay_leech24(x[2250:])], dim=0)
    assert torch.allclose(q_chunked, q_small, atol=1e-4)


def test_eval_fidelity_no_verify_checksum(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    hf = transformers.LlamaForCausalLM(cfg).eval()
    p = str(tmp_path / "m.weft")
    convert_model_to_weft(
        {k: v.detach().clone() for k, v in hf.state_dict().items()},
        cfg.to_dict(),
        p,
        base_rank=16,
        adaptive_rank=False,
    )
    report = evaluate_model_health(str(tmp_path), packed_runtime=True, verify_checksum=False)
    assert report["all_layers_numerically_stable"] is True


@requires_cuda_triton
def test_triton_residual_rms_norm_and_fp32_batched_prefill():
    from weft.e8_polytope import _try_triton_e8_packed_gemv
    from weft.leech_polytope import _try_triton_leech24_packed_gemm

    torch.manual_seed(0)
    res = torch.randn(4, 256, device="cuda")
    delta = torch.randn(4, 256, device="cuda")
    w = torch.randn(256, device="cuda")
    h_out, norm_out = _try_triton_residual_rms_norm(res, delta, w, 1e-5, 0.0)
    h_ref = res + delta
    norm_ref = h_ref * torch.rsqrt(h_ref.pow(2).mean(-1, keepdim=True) + 1e-5) * w
    assert (h_out - h_ref).abs().max().item() < 1e-6
    assert (norm_out - norm_ref).abs().max().item() < 1e-5

    M, K = 48, 64
    nb = K // 8
    x = torch.randn(19, K, device="cuda", dtype=torch.float32)
    sh = torch.randn(M, device="cuda", dtype=torch.float32)
    sg = torch.randn(K, device="cuda", dtype=torch.float32)
    p_u8 = torch.randint(0, 256, (M, nb * 4), device="cuda", dtype=torch.uint8)
    bs_fp = torch.rand(M, nb, device="cuda", dtype=torch.float32) + 0.1
    yb = _try_triton_e8_packed_gemv(x, p_u8, bs_fp, sh, sg, None, M, K, nb, super_scale=None, u4_scales=False)
    ys = torch.cat([_try_triton_e8_packed_gemv(x[i:i + 1], p_u8, bs_fp, sh, sg, None, M, K, nb, super_scale=None, u4_scales=False) for i in range(19)], dim=0)
    assert (yb - ys).abs().max().item() < 1e-4

    K3 = 72
    nb3 = K3 // 24
    x3 = torch.randn(19, K3, device="cuda", dtype=torch.float32)
    sg3 = torch.randn(K3, device="cuda", dtype=torch.float32)
    p3 = torch.randint(0, 256, (M, nb3 * 12), device="cuda", dtype=torch.uint8)
    bs_fp3 = torch.rand(M, nb3, device="cuda", dtype=torch.float32) + 0.1
    yb3 = _try_triton_leech24_packed_gemm(x3, p3, bs_fp3, sh, sg3, None, M, K3, nb3, super_scale=None, u4_scales=False)
    ys3 = torch.cat([_try_triton_leech24_packed_gemm(x3[i:i + 1], p3, bs_fp3, sh, sg3, None, M, K3, nb3, super_scale=None, u4_scales=False) for i in range(19)], dim=0)
    assert (yb3 - ys3).abs().max().item() < 1e-4


@requires_cuda_triton
@pytest.mark.parametrize("u4", [False, True])
def test_e8_and_leech24_2shell_b1_triton_parity(u4: bool):
    from weft.e8_polytope import quantize_block_scales_u4, quantize_block_scales_u8, quantize_linear_e8
    from weft.leech_polytope import quantize_linear_leech24

    qfn = quantize_block_scales_u4 if u4 else quantize_block_scales_u8
    torch.manual_seed(0)
    w_e8 = torch.randn(32, 64, device="cuda")
    m_e8 = quantize_linear_e8(w_e8, num_shells=2, pack_int4=True)
    m_e8.u4_scales = u4
    m_e8.bs_u8, m_e8.super_scale = qfn(m_e8.block_scale)
    ebs0, ess0 = qfn(m_e8.extra_block_scale[0])
    setattr(m_e8, m_e8.extra_bs_u8[0], ebs0)
    setattr(m_e8, m_e8.extra_super_scale[0], ess0)
    x_e8 = torch.randn(1, 64, device="cuda")
    with torch.no_grad():
        y_tri = m_e8(x_e8)
        y_ref = F.linear(x_e8, m_e8.reconstruct_weight().to(x_e8.dtype), m_e8.bias)
    assert (y_tri - y_ref).abs().max().item() < 5e-3

    w_l24 = torch.randn(32, 72, device="cuda")
    m_l24 = quantize_linear_leech24(w_l24, num_shells=2, pack_int4=True)
    m_l24.u4_scales = u4
    m_l24.bs_u8, m_l24.super_scale = qfn(m_l24.block_scale)
    lbs0, lss0 = qfn(m_l24.extra_block_scale[0])
    setattr(m_l24, m_l24.extra_bs_u8[0], lbs0)
    setattr(m_l24, m_l24.extra_super_scale[0], lss0)
    x_l24 = torch.randn(1, 72, device="cuda")
    with torch.no_grad():
        y_tri2 = m_l24(x_l24)
        y_ref2 = F.linear(x_l24, m_l24.reconstruct_weight().to(x_l24.dtype), m_l24.bias)
    assert (y_tri2 - y_ref2).abs().max().item() < 5e-3


@requires_cuda_triton
def test_e8_1bpw_ldlq_cudagraph_parity(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    hf = transformers.LlamaForCausalLM(cfg).eval()
    p = str(tmp_path / "m1bpw.weft")
    convert_model_to_weft(
        {k: v.detach().clone() for k, v in hf.state_dict().items()},
        cfg.to_dict(),
        p,
        quant_mode="e8_1bpw_ldlq",
    )
    m = UniversalSubBitModel([p], packed_runtime=True, verify_checksum=False).to("cuda")
    ids = torch.tensor([[1, 2, 3, 4]], device="cuda")
    assert torch.equal(
        m.generate(ids, max_new_tokens=8, use_cuda_graph=False),
        m.generate(ids, max_new_tokens=8, use_cuda_graph=True),
    )


def test_weft_bench_decode_cli_help():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "weft.cli", "bench-decode", "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "Benchmark WEFT 4L-1024" in r.stdout


@requires_cuda_triton
def test_weft_roundtrip_pre_vs_post_gate():
    from scripts.eval_hf_subbit_quality import evaluate_weft_roundtrip

    class _ToyTok:
        chat_template = "{# Google Gemma 4 Canonical Chat Template #}<|turn>user\n<turn|>"
        bos_token = "<bos>"
        eos_token = "<eos>"
        eos_token_id = 2
        unk_token_id = 0
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok):
            return 3 if tok == "<turn|>" else 0

        def __call__(self, text, return_tensors="pt", add_special_tokens=True):
            ids = [max(1, (ord(c) % 60) + 1) for c in text[:16]]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(x)) for x in ids)

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
    )
    hf = transformers.LlamaForCausalLM(cfg).eval()
    rep = evaluate_weft_roundtrip(
        quant_mode="e8_ldlq",
        max_new_tokens=6,
        min_cos_sim=0.5,
        max_kl_div=5.0,
        device="cuda",
        prompts=["hello world", "quantum lattice"],
        hf_model=hf,
        tokenizer=_ToyTok(),
    )
    assert rep["passed"] is True
    assert rep["chat_template_used"] is True
    assert rep["chat_family"] == "gemma4"
    assert rep["reload_stats"]["zeroed_parameters"] > 0
    assert rep["reload_stats"]["quant_replaced"] == 14
    assert rep["avg_cos_sim"] > 0.5
    assert len(rep["rows"]) == 2


def test_distill_weft_scales_kl_reduces_kl():
    from weft.converter import factorize_linear_layer
    from weft.distill import distill_weft_scales_kl, precompute_teacher_probs

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    teacher = transformers.LlamaForCausalLM(cfg).eval()
    import copy
    student = copy.deepcopy(teacher).eval()
    for name, mod in list(student.named_modules()):
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            sub = factorize_linear_layer(mod.weight.data, bias=(mod.bias.data if mod.bias is not None else None), base_rank=16, adaptive_rank=False)
            parent_name, _, attr = name.rpartition(".")
            setattr(student.get_submodule(parent_name) if parent_name else student, attr, sub)

    sample_ids = [torch.randint(1, 63, (1, 8)) for _ in range(3)]
    t_probs = precompute_teacher_probs(teacher, sample_ids)
    stats = distill_weft_scales_kl(student, sample_ids, t_probs, steps=20, lr=1e-2)
    assert stats["num_scale_params"] > 0
    assert stats["best_kl"] < stats["initial_kl"]


def test_rvq_embedding_roundtrip_beats_pq(tmp_path):
    import numpy as np
    from weft.format import WeftModelContainer, dequantize_embedding_pq, quantize_embedding_pq

    rng = np.random.default_rng(0)
    w = rng.standard_normal((1024, 128)).astype(np.float32)
    c_pq, cent_pq = quantize_embedding_pq(w, subdim=32, iters=6)
    err_pq = float(np.linalg.norm(dequantize_embedding_pq(c_pq, cent_pq).astype(np.float32) - w))

    cont = WeftModelContainer(metadata={"hidden_size": 128, "vocab_size": 1024})
    cont.add_dense_tensor("embed.weight", w, quantize_pq=True, pq_subdim=32)
    p = str(tmp_path / "rvq.weft")
    cont.save(p)
    loaded = WeftModelContainer.load(p, verify_checksum=True)
    w_rvq = loaded.dense["embed.weight"].astype(np.float32)
    err_rvq = float(np.linalg.norm(w_rvq - w))
    assert err_rvq < err_pq


def test_blockwise_distill_and_zipf_rvq():
    import numpy as np
    from weft.converter import factorize_linear_layer
    from weft.distill import distill_block_scales_mse
    from weft.format import dequantize_embedding_zipf_rvq, quantize_embedding_zipf_rvq

    torch.manual_seed(0)
    teacher_lin = torch.nn.Linear(64, 64, bias=False)
    student_lin = factorize_linear_layer(teacher_lin.weight.data, base_rank=16, adaptive_rank=False).float()
    xs = [torch.randn(2, 8, 64) for _ in range(3)]
    ys = [teacher_lin(x).detach() for x in xs]
    stats = distill_block_scales_mse(student_lin, xs, ys, steps=20, lr=1e-2)
    assert stats["best_mse"] < stats["initial_mse"]

    rng = np.random.default_rng(1)
    w = rng.standard_normal((2048, 64)).astype(np.float32)
    h, c0, cent0, c1, cent1 = quantize_embedding_zipf_rvq(w, head_rows=512, subdim=32, iters=6)
    rec = dequantize_embedding_zipf_rvq(h, c0, cent0, c1, cent1)
    assert rec.shape == w.shape
    assert np.allclose(rec[:512].astype(np.float32), w[:512], atol=1e-2)


def test_subbyte_packing_and_zipf_calib():
    import numpy as np
    from weft.calibration import build_zipf_calib_ids
    from weft.format import pack_subbyte_indices, unpack_subbyte_indices

    rng = np.random.default_rng(0)
    for bits in (4, 6):
        arr = rng.integers(0, 1 << bits, size=101, dtype=np.uint8)
        packed, total = pack_subbyte_indices(arr, bits=bits)
        rec = unpack_subbyte_indices(packed, total, bits=bits)
        assert np.array_equal(arr, rec)

    batches = build_zipf_calib_ids(vocab_size=1000, seq_len=64, num_batches=3, seed=0)
    assert len(batches) == 3
    assert batches[0].shape == (1, 64)


def test_points_7_10_13_shared_basis_leech1bpw_and_frames():
    from weft.format import joint_compress_per_layer_basis
    from weft.incoherence_rotation import get_shared_rademacher_signs
    from weft.leech_polytope import quantize_linear_leech24_1bpw

    # Point 13: shared frame identity
    s1 = get_shared_rademacher_signs(128, seed=0)
    s2 = get_shared_rademacher_signs(128, seed=0)
    assert s1 is s2

    # Point 10: 1-BPW Leech-24 codebook linear
    torch.manual_seed(0)
    w = torch.randn(48, 96)
    l24 = quantize_linear_leech24_1bpw(w)
    assert l24.bits_per_weight() <= 1.5
    x = torch.randn(2, 96)
    y = l24(x)
    assert y.shape == (2, 48)

    # Point 7: shared per_layer basis
    emb = torch.randn(64, 128)
    proj = torch.randn(128, 32)
    ec, qb, pc = joint_compress_per_layer_basis(emb, proj, rank=32)
    assert ec.shape == (64, 32) and qb.shape == (128, 32) and pc.shape == (32, 32)


def test_points_4_15_lm_head_and_coset_consistency():
    from weft.e8_polytope import nearest_e8, verify_e8_coset_consistency
    from weft.format import factorize_lm_head_lowrank_sparse

    torch.manual_seed(0)
    lm_w = torch.randn(256, 64)
    fac = factorize_lm_head_lowrank_sparse(lm_w, rank=16, outlier_frac=0.05)
    assert fac["u_i8"].shape == (256, 16)
    assert fac["outlier_idx"].numel() == 12

    pts = nearest_e8(torch.randn(32, 8))
    assert verify_e8_coset_consistency(pts) is True
    bad = pts.clone()
    bad[0, 0] += 0.25
    assert verify_e8_coset_consistency(bad) is False


def test_points_16_17_18_blockdiag_crosslayer_and_spectral():
    from weft.converter import allocate_spectral_decay_modes, factorize_cross_layer_shared_basis
    from weft.format import BlockDiagonalSubBitLinear

    # Point 16: BlockDiagonalSubBitLinear
    blk = BlockDiagonalSubBitLinear(64, 128, num_groups=4, rank_per_group=16, bias=True)
    y = blk(torch.randn(2, 64))
    assert y.shape == (2, 128)

    # Point 17: Cross-layer shared basis
    ws = [torch.randn(32, 64) for _ in range(3)]
    u_r, v_r, l_scales = factorize_cross_layer_shared_basis(ws, rank=16)
    assert u_r.shape == (32, 16) and v_r.shape == (64, 16) and len(l_scales) == 3

    # Point 18: Spectral-decay adaptive bit allocation
    sd = {"layers.0.mlp.gate_proj.weight": torch.randn(32, 64)}
    plan = allocate_spectral_decay_modes(sd)
    assert plan["layers.0.mlp.gate_proj"] in ("e8_1bpw_ldlq", "leech24_ldlq")


def test_points_20_22_24_moe_cpu_offload_and_ste():
    from weft.converter import allocate_moe_expert_modes, factorize_linear_layer
    from weft.distill import distill_block_scales_cpu_offload, ste_binarize

    # Point 20: MoE expert tiering
    sd = {
        "layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(32, 64),
        "layers.0.mlp.experts.0.gate_proj.weight": torch.randn(32, 64),
        "layers.0.mlp.experts.1.gate_proj.weight": torch.randn(32, 64),
    }
    plan = allocate_moe_expert_modes(sd, hot_experts={0})
    assert plan["layers.0.mlp.shared_expert.gate_proj"] == "leech24_ldlq"
    assert plan["layers.0.mlp.experts.0.gate_proj"] == "leech24_ldlq"
    assert plan["layers.0.mlp.experts.1.gate_proj"] == "e8_1bpw_ldlq"

    # Point 24: STE bitboard binarization
    w = torch.tensor([-0.5, 0.25, 0.0], requires_grad=True)
    b = ste_binarize(w)
    assert torch.equal(b.detach(), torch.tensor([-1.0, 1.0, 1.0]))
    b.sum().backward()
    assert torch.equal(w.grad, torch.ones(3))

    # Point 22: CPU-offloaded optimizer states
    torch.manual_seed(0)
    t_lin = torch.nn.Linear(64, 64, bias=False)
    s_lin = factorize_linear_layer(t_lin.weight.data, base_rank=16, adaptive_rank=False).float()
    xs = [torch.randn(2, 8, 64) for _ in range(2)]
    ys = [t_lin(x).detach() for x in xs]
    stats = distill_block_scales_cpu_offload(s_lin, xs, ys, steps=15, lr=1e-2)
    assert stats["best_mse"] <= stats["initial_mse"]


def test_points_25_32_cuts_and_asymptotic_bpw():
    from weft.distill import select_proof_guided_cuts
    from weft.e8_polytope import quantize_linear_e8_1bpw
    from weft.format import WeftModelContainer, compute_container_asymptotic_bpw

    cuts = select_proof_guided_cuts({"l0": 0.1, "l1": 0.45, "l2": 0.25}, max_cuts=2)
    assert cuts == ["l1", "l2"]

    cont = WeftModelContainer()
    cont.add_e8_1bpw_linear("l0", quantize_linear_e8_1bpw(torch.randn(32, 64)))
    bpw = compute_container_asymptotic_bpw(cont)
    assert 1.0 <= bpw["quant_bpw"] <= 3.0


def test_points_35_37_39_kv_zstd_and_manifest(tmp_path):
    from scripts.rebuild_and_verify_fleet import write_fleet_manifest
    from weft.format import compress_payload_block, decompress_payload_block
    from weft.serve_any import QuantizedPagedKVCache

    # Point 35: QuantizedPagedKVCache
    kv = QuantizedPagedKVCache(num_layers=2, num_kv_heads=2, head_dim=16, max_seq_len=32)
    k = torch.randn(1, 2, 4, 16)
    v = torch.randn(1, 2, 4, 16)
    k_out, v_out = kv.update(0, 0, k, v)
    assert torch.allclose(k_out, k, atol=0.05) and torch.allclose(v_out, v, atol=0.05)

    # Point 37: compress/decompress payload block
    raw = b"weft-payload-" * 64
    comp, codec = compress_payload_block(raw)
    assert decompress_payload_block(comp, codec=codec) == raw

    # Point 39: Fleet manifest
    wf = tmp_path / "m.weft"
    wf.write_bytes(b"WEFTMOD\x01")
    mp = tmp_path / "manifest.json"
    write_fleet_manifest([{"model": "m", "quant_mode": "e8_ldlq", "passed": True, "weft_path": str(wf), "weft_size_mb": 0.01}], mp)
    assert mp.exists() and "sha256" in mp.read_text()


def test_point_27_certify_intervals_e8_and_leech24(tmp_path):
    from weft.converter import convert_model_to_weft

    sd = {"l0.weight": torch.randn(24, 48)}
    for mode in ("e8_ldlq", "leech24_ldlq"):
        _, cert = convert_model_to_weft(sd, {"hidden_size": 48, "vocab_size": 100}, str(tmp_path / f"{mode}.weft"), quant_mode=mode, certify_intervals=True)
        assert cert is not None and "l0" in cert
        assert cert["l0"]["is_strictly_bounded_below_one"] is True


def test_stage1_carvq_corrective_adaptor():
    from weft.format import apply_carvq_corrective_adaptor, fit_carvq_corrective_adaptor

    torch.manual_seed(0)
    w_orig = torch.randn(512, 64)
    w_quant = torch.round(w_orig * 2.0) / 2.0
    err_before = float(torch.norm(w_orig - w_quant))
    a, b = fit_carvq_corrective_adaptor(w_orig, w_quant, rank=16)
    w_corr = apply_carvq_corrective_adaptor(w_quant, a, b)
    err_after = float(torch.norm(w_orig - w_corr))
    assert err_after < err_before


def test_stage2_nanoquant_admm_solver():
    from weft.converter import factorize_linear_admm

    torch.manual_seed(0)
    w = torch.randn(64, 128)
    layer = factorize_linear_admm(w, rank=32, admm_iters=10)
    y = layer(torch.randn(2, 128))
    assert y.shape == (2, 64)
    w_hat = layer.reconstruct_weight()
    assert float(torch.norm(w_hat)) > 0.0


def test_stage3_proof_guided_block_distill():
    from weft.distill import distill_blocks_proof_guided
    from weft.format import WeftSubBitLinear

    torch.manual_seed(0)
    b0 = WeftSubBitLinear(32, 32, rank=16)
    b1 = WeftSubBitLinear(32, 32, rank=16)
    x = [torch.randn(2, 32)]
    y0 = [torch.randn(2, 32)]
    y1 = [torch.randn(2, 32)]
    res = distill_blocks_proof_guided(
        blocks=[("block0", b0), ("block1", b1)],
        block_inputs=[x, x],
        teacher_outputs=[y0, y1],
        layer_errors={"block0": 0.1, "block1": 0.9},
        max_cuts=1,
        steps=4,
        lr=1e-2,
    )
    assert res["selected_cuts"] == ["block1"]
    assert res["total_blocks_distilled"] == 1
    assert res["per_block"]["block1"]["best_mse"] <= res["per_block"]["block1"]["initial_mse"]
