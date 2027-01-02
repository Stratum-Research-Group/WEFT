import torch

from weft.calibration import refit_polytope_scales_adamw
from weft.e8_polytope import quantize_linear_e8_incoherent, quantize_linear_e8_ldlq


def test_e8_ldlq_reduces_anisotropic_output_mse():
    torch.manual_seed(0)
    W = torch.randn(32, 64)
    X = torch.randn(128, 64)
    X[:, :8] *= 8.0  # strong anisotropic activation channels

    with torch.no_grad():
        y_ref = X @ W.t()
        q_ind = quantize_linear_e8_incoherent(W, seed=1)
        mse_ind = torch.nn.functional.mse_loss(q_ind(X), y_ref).item()

    q_ldlq = quantize_linear_e8_ldlq(W, X, seed=1)
    q_ldlq = refit_polytope_scales_adamw(q_ldlq, W, X, steps=25, lr=2e-2)
    with torch.no_grad():
        mse_ldlq = torch.nn.functional.mse_loss(q_ldlq(X), y_ref).item()

    assert torch.isfinite(q_ldlq(X)).all()
    assert mse_ldlq < mse_ind


def test_convert_model_e8_ldlq_e2e(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(32, 16))
    x_cal = torch.randn(32, 32)
    out_file = tmp_path / "ldlq.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="e8_ldlq", calib_inputs={"0": x_cal})
    loaded = WeftModelContainer.load(str(out_file))
    layer = loaded.get_e8_linear("0")
    assert torch.isfinite(layer(x_cal)).all()


def test_convert_model_e8_ldlq_pack_int4(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(2)
    model = torch.nn.Sequential(torch.nn.Linear(32, 16))
    x_cal = torch.randn(32, 32)
    out_file = tmp_path / "ldlq_p4.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="e8_ldlq", calib_inputs={"0": x_cal}, pack_int4=True)
    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["0"].get("packed_int4") is True
    layer = loaded.get_e8_linear("0")
    assert torch.isfinite(layer(x_cal)).all()


def test_e8_ldlq_smoothquant():
    torch.manual_seed(4)
    W = torch.randn(16, 32)
    X = torch.randn(32, 32)
    X[:, :4] *= 12.0
    q = quantize_linear_e8_ldlq(W, X, seed=1, use_smoothquant=True)
    with torch.no_grad():
        y_ref = X @ W.t()
        y = q(X)
        cos = torch.nn.functional.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0).item()
    assert y.shape == (32, 16)
    assert torch.isfinite(y).all()
    assert cos > 0.95


def test_refit_polytope_scales_adamw_preserves_norm_with_large_bias():
    from weft.calibration import refit_polytope_scales_adamw

    torch.manual_seed(7)
    W = torch.randn(32, 64) * 0.05
    b = torch.linspace(-400.0, 400.0, 32)
    X = torch.randn(96, 64)
    q = quantize_linear_e8_ldlq(W, X, bias=b, pack_int4=True, num_shells=2)
    q_refit = refit_polytope_scales_adamw(q, W, X, steps=20)
    with torch.no_grad():
        ratio = float(torch.norm(q_refit.reconstruct_weight().float()) / torch.norm(W.float()))
    assert 0.5 <= ratio <= 1.5


def test_e8_packed_runtime_exact_match(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(11)
    model = torch.nn.Sequential(torch.nn.Linear(32, 16))
    x_cal = torch.randn(32, 32)
    out_file = tmp_path / "e8_packed_rt.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(out_file),
        quant_mode="e8_ldlq",
        calib_inputs={"0": x_cal},
        pack_int4=True,
        num_shells=2,
    )
    loaded = WeftModelContainer.load(str(out_file))
    unpacked = loaded.get_e8_linear("0", packed_runtime=False)
    packed = loaded.get_e8_linear("0", packed_runtime=True)
    assert packed.base_e8.e8_points is None
    assert packed.base_e8.packed_e8_points is not None
    with torch.no_grad():
        torch.testing.assert_close(packed(x_cal), unpacked(x_cal), atol=1e-4, rtol=1e-4)


def test_incoherent_leech24_multishell_roundtrip(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(13)
    model = torch.nn.Sequential(torch.nn.Linear(48, 16))
    x_cal = torch.randn(32, 48)
    out_file = tmp_path / "l24_inc_2sh.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(out_file),
        quant_mode="leech24_incoherent",
        calib_inputs={"0": x_cal},
        pack_int4=True,
        num_shells=2,
        use_smoothquant=True,
    )
    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["0"]["kind"] == "leech24_incoherent"
    layer = loaded.get_e8_linear("0")
    with torch.no_grad():
        y = layer(x_cal)
    assert y.shape == (32, 16)
    assert torch.isfinite(y).all()


def test_e8_1bpw_codebook_and_superblock_scales():
    from weft.e8_polytope import dequantize_block_scales_u8, quantize_block_scales_u8, quantize_linear_e8_1bpw

    torch.manual_seed(17)
    W = torch.randn(16, 64)
    X = torch.randn(12, 64)
    layer = quantize_linear_e8_1bpw(W)
    with torch.no_grad():
        y_ref = X @ W.t()
        y = layer(X)
        cos = torch.nn.functional.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0).item()
    assert y.shape == (12, 16)
    assert torch.isfinite(y).all()
    assert cos > 0.85

    bs = torch.rand(8, 16, 1) * 0.5 + 0.01
    bs_u8, ss = quantize_block_scales_u8(bs)
    bs_rec = dequantize_block_scales_u8(bs_u8, ss)
    torch.testing.assert_close(bs_rec, bs, atol=5e-3, rtol=1e-2)


def test_e8_zlib_compression_roundtrip(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(19)
    model = torch.nn.Sequential(torch.nn.Linear(64, 32))
    x_cal = torch.randn(32, 64)
    p_raw = tmp_path / "raw.weft"
    p_cmp = tmp_path / "cmp.weft"
    c_raw, _ = convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(p_raw), quant_mode="e8_incoherent", pack_int4=True, num_shells=2)
    c_raw.save(str(p_cmp), compress_entropy=True)
    assert p_cmp.stat().st_size <= p_raw.stat().st_size
    loaded = WeftModelContainer.load(str(p_cmp))
    l_raw = c_raw.get_e8_linear("0")
    l_cmp = loaded.get_e8_linear("0")
    with torch.no_grad():
        torch.testing.assert_close(l_cmp(x_cal), l_raw(x_cal))


def test_leech24_packed_runtime_exact_match(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(23)
    model = torch.nn.Sequential(torch.nn.Linear(48, 16))
    x_cal = torch.randn(16, 48)
    out_file = tmp_path / "l24_prt.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="leech24_incoherent", pack_int4=True, num_shells=2)
    loaded = WeftModelContainer.load(str(out_file))
    unpacked = loaded.get_e8_linear("0", packed_runtime=False)
    packed = loaded.get_e8_linear("0", packed_runtime=True)
    assert packed.base_l24.leech_points is None
    assert packed.base_l24.packed_leech_points is not None
    with torch.no_grad():
        torch.testing.assert_close(packed(x_cal), unpacked(x_cal), atol=1e-4, rtol=1e-4)


def test_triton_e8_packed_gemv_cuda():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.e8_polytope import quantize_linear_e8

    torch.manual_seed(29)
    W = torch.randn(32, 64, device="cuda")
    b = torch.randn(32, device="cuda")
    layer = quantize_linear_e8(W, bias=b, pack_int4=True, num_shells=1).eval()
    x = torch.randn(1, 64, device="cuda")
    with torch.no_grad():
        y_ref = layer(x)
        layer.pack_to_int4_buffers()
        y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-3, rtol=1e-3)


def test_e8_1bpw_ldlq_multishell_and_embed_i8(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(31)
    sd = {
        "model.embed_tokens.weight": torch.randn(64, 64) * 0.1,
        "0.weight": torch.randn(32, 64),
        "0.bias": torch.randn(32),
    }
    x_cal = torch.randn(32, 64)
    out_file = tmp_path / "e8_1bpw_ldlq_2sh.weft"
    convert_model_to_weft(
        sd,
        {"arch": "test"},
        str(out_file),
        quant_mode="e8_1bpw_ldlq",
        calib_inputs={"0": x_cal},
        num_shells=2,
        use_smoothquant=True,
        quantize_embeddings=True,
        compress_entropy=True,
    )
    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["0"]["kind"] == "e8_1bpw_incoherent"
    assert loaded.e8_layers["0"]["num_shells"] == 2
    assert "model.embed_tokens.weight" in loaded.dense
    assert loaded.dense["model.embed_tokens.weight"].dtype.name == "float16"
    layer = loaded.get_e8_linear("0")
    with torch.no_grad():
        y = layer(x_cal)
    assert y.shape == (32, 32)
    assert torch.isfinite(y).all()


def test_triton_e8_2shell_and_1bpw_cuda():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.e8_polytope import quantize_linear_e8, quantize_linear_e8_1bpw

    torch.manual_seed(37)
    W = torch.randn(32, 64, device="cuda")
    b = torch.randn(32, device="cuda")
    x = torch.randn(1, 64, device="cuda")

    l2 = quantize_linear_e8(W, bias=b, pack_int4=True, num_shells=2).eval()
    with torch.no_grad():
        y2_ref = l2(x)
        l2.pack_to_int4_buffers()
        y2_triton = l2(x)
    torch.testing.assert_close(y2_triton, y2_ref, atol=1e-3, rtol=1e-3)

    l1 = quantize_linear_e8_1bpw(W, bias=b, num_shells=1).eval()
    with torch.no_grad():
        y1_triton = l1(x)
        w1 = l1.reconstruct_weight().to(x.dtype)
        y1_ref = torch.nn.functional.linear(x, w1, b.to(x.dtype))
    torch.testing.assert_close(y1_triton, y1_ref, atol=1e-3, rtol=1e-3)

    l1_2sh = quantize_linear_e8_1bpw(W, bias=b, num_shells=2).eval()
    with torch.no_grad():
        y12_triton = l1_2sh(x)
        w12 = l1_2sh.reconstruct_weight().to(x.dtype)
        y12_ref = torch.nn.functional.linear(x, w12, b.to(x.dtype))
    torch.testing.assert_close(y12_triton, y12_ref, atol=1e-3, rtol=1e-3)


def test_e8_u8_scales_and_int4_embed_roundtrip(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(41)
    sd = {
        "model.embed_tokens.weight": torch.randn(64, 64) * 0.1,
        "0.weight": torch.randn(32, 64),
        "0.bias": torch.randn(32),
    }
    x_cal = torch.randn(32, 64)
    out_file = tmp_path / "e8_u8_i4embed.weft"
    convert_model_to_weft(
        sd,
        {"arch": "test"},
        str(out_file),
        quant_mode="e8_ldlq",
        calib_inputs={"0": x_cal},
        pack_int4=True,
        num_shells=2,
        u8_scales=True,
        quantize_embeddings_int4=True,
        compress_entropy=True,
    )
    loaded = WeftModelContainer.load(str(out_file))
    assert "super_scale" in loaded.e8_layers["0"]
    assert loaded.dense["model.embed_tokens.weight"].dtype.name == "float16"
    layer = loaded.get_e8_linear("0")
    with torch.no_grad():
        y = layer(x_cal)
    assert y.shape == (32, 32)
    assert torch.isfinite(y).all()


def test_e8_1bpw_cpp_avx512_gemv():
    from weft.e8_polytope import quantize_linear_e8_1bpw

    torch.manual_seed(43)
    W = torch.randn(32, 64)
    b = torch.randn(32)
    layer = quantize_linear_e8_1bpw(W, bias=b, num_shells=1).eval()
    x = torch.randn(1, 64)
    with torch.no_grad():
        y_cpp = layer(x)
        w_ref = layer.reconstruct_weight()
        y_ref = torch.nn.functional.linear(x, w_ref, b)
    torch.testing.assert_close(y_cpp, y_ref, atol=1e-3, rtol=1e-3)

    layer2 = quantize_linear_e8_1bpw(W, bias=b, num_shells=2).eval()
    with torch.no_grad():
        y2_cpp = layer2(x)
        w2_ref = layer2.reconstruct_weight()
        y2_ref = torch.nn.functional.linear(x, w2_ref, b)
    torch.testing.assert_close(y2_cpp, y2_ref, atol=1e-3, rtol=1e-3)


def test_leech24_u8_scales_roundtrip(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(47)
    model = torch.nn.Sequential(torch.nn.Linear(48, 16))
    x = torch.randn(16, 48)
    out_file = tmp_path / "l24_u8.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="leech24_incoherent", pack_int4=True, num_shells=2, u8_scales=True)
    loaded = WeftModelContainer.load(str(out_file))
    assert "super_scale" in loaded.e8_layers["0"]
    layer = loaded.get_e8_linear("0", packed_runtime=True)
    with torch.no_grad():
        y = layer(x)
    assert y.shape == (16, 16)
    assert torch.isfinite(y).all()


def test_triton_batched_gemm_cuda():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.e8_polytope import quantize_linear_e8, quantize_linear_e8_1bpw

    torch.manual_seed(53)
    W = torch.randn(32, 64, device="cuda")
    b = torch.randn(32, device="cuda")
    x = torch.randn(4, 64, device="cuda")
    l_e8 = quantize_linear_e8(W, bias=b, pack_int4=True, num_shells=2).eval()
    with torch.no_grad():
        y_ref = l_e8(x)
        l_e8.pack_to_int4_buffers()
        y_tri = l_e8(x)
    torch.testing.assert_close(y_tri, y_ref, atol=1e-3, rtol=1e-3)

    l_1b = quantize_linear_e8_1bpw(W, bias=b, num_shells=2).eval()
    with torch.no_grad():
        y1_tri = l_1b(x)
        y1_ref = torch.nn.functional.linear(x, l_1b.reconstruct_weight().to(x.dtype), b.to(x.dtype))
    torch.testing.assert_close(y1_tri, y1_ref, atol=1e-3, rtol=1e-3)


def test_keep_packed_embeddings_roundtrip(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(59)
    sd = {"model.embed_tokens.weight": torch.randn(32, 16) * 0.1}
    p = tmp_path / "emb_i4.weft"
    convert_model_to_weft(sd, {"arch": "test"}, str(p), quantize_embeddings_int4=True)
    c_packed = WeftModelContainer.load(str(p), keep_packed_embeddings=True)
    assert "model.embed_tokens.weight.__i4scale__" in c_packed.dense
    assert c_packed.dense["model.embed_tokens.weight"].dtype.name == "uint8"


def test_triton_e8_packed_u8_scales_cuda(tmp_path):
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(61)
    model = torch.nn.Sequential(torch.nn.Linear(64, 32))
    x = torch.randn(4, 64, device="cuda")
    p = tmp_path / "e8_u8_tri.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(p), quant_mode="e8", pack_int4=True, num_shells=2, u8_scales=True)
    c = WeftModelContainer.load(str(p))
    unpacked = c.get_e8_linear("0", packed_runtime=False).to("cuda").eval()
    packed = c.get_e8_linear("0", packed_runtime=True).to("cuda").eval()
    assert packed.bs_u8 is not None and packed.block_scale is None
    with torch.no_grad():
        torch.testing.assert_close(packed(x), unpacked(x), atol=1e-2, rtol=1e-2)


def test_triton_leech24_and_fwht_cuda():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.incoherence_rotation import apply_incoherence_transform, fwht, make_rademacher_signs
    from weft.leech_polytope import quantize_linear_leech24

    torch.manual_seed(67)
    x = torch.randn(4, 48, device="cuda")
    signs = make_rademacher_signs(48, seed=3, device="cuda")
    with torch.no_grad():
        y_tri = apply_incoherence_transform(x, signs, block_dim=16)
        y_ref = fwht(x * signs, block_dim=16)
    torch.testing.assert_close(y_tri, y_ref, atol=1e-4, rtol=1e-4)

    W = torch.randn(16, 48, device="cuda")
    b = torch.randn(16, device="cuda")
    l24 = quantize_linear_leech24(W, bias=b, num_shells=2, pack_int4=True).eval()
    with torch.no_grad():
        y24_ref = l24(x)
        l24.pack_to_int4_buffers()
        y24_tri = l24(x)
    torch.testing.assert_close(y24_tri, y24_ref, atol=1e-3, rtol=1e-3)


def test_triton_invert_incoherence_and_leech24_u8_cuda(tmp_path):
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer
    from weft.incoherence_rotation import fwht, invert_incoherence_transform, make_rademacher_signs

    torch.manual_seed(71)
    x = torch.randn(4, 48, device="cuda")
    signs = make_rademacher_signs(48, seed=5, device="cuda")
    with torch.no_grad():
        y_inv_tri = invert_incoherence_transform(x, signs, block_dim=16)
        y_inv_ref = fwht(x, block_dim=16) * signs
    torch.testing.assert_close(y_inv_tri, y_inv_ref, atol=1e-4, rtol=1e-4)

    model = torch.nn.Sequential(torch.nn.Linear(48, 16))
    p = tmp_path / "l24_u8_tri.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="leech24_incoherent",
        pack_int4=True,
        num_shells=2,
        u8_scales=True,
    )
    c = WeftModelContainer.load(str(p))
    unpacked = c.get_e8_linear("0", packed_runtime=False).to("cuda").eval()
    packed = c.get_e8_linear("0", packed_runtime=True).to("cuda").eval()
    assert packed.base_l24.bs_u8 is not None and packed.base_l24.block_scale is None
    with torch.no_grad():
        torch.testing.assert_close(packed(x), unpacked(x), atol=1e-2, rtol=1e-2)


def test_cli_inspect_and_bench_e8(tmp_path, capsys):
    from weft.cli import benchmark_model, inspect_model
    from weft.converter import convert_model_to_weft

    torch.manual_seed(73)
    model = torch.nn.Sequential(torch.nn.Linear(64, 32))
    p = tmp_path / "cli_e8.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="e8_1bpw_ldlq",
        num_shells=2,
        u8_scales=True,
    )
    inspect_model(str(p))
    out_inspect = capsys.readouterr().out
    assert "e8_layers" in out_inspect.lower() or "polytope" in out_inspect.lower()
    benchmark_model(str(p))
    out_bench = capsys.readouterr().out
    assert "e8" in out_bench.lower()


def test_triton_fwht_smooth_scales_cuda():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from weft.incoherence_rotation import apply_incoherence_transform, fwht, make_rademacher_signs

    torch.manual_seed(79)
    x = torch.randn(4, 48, device="cuda")
    signs = make_rademacher_signs(48, seed=9, device="cuda")
    sq = torch.rand(48, device="cuda") + 0.5
    with torch.no_grad():
        y_tri = apply_incoherence_transform(x, signs, block_dim=16, smooth_scales=sq)
        y_ref = fwht((x / sq) * signs, block_dim=16)
    torch.testing.assert_close(y_tri, y_ref, atol=1e-4, rtol=1e-4)


def test_cli_eval_and_eval_fidelity_e8(tmp_path, capsys):
    from weft.cli import evaluate_model
    from weft.converter import convert_model_to_weft
    from weft.eval_fidelity import evaluate_model_health

    torch.manual_seed(83)
    model = torch.nn.Sequential(torch.nn.Linear(48, 16))
    p = tmp_path / "eval_l24.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="leech24_incoherent",
        num_shells=2,
        pack_int4=True,
        u8_scales=True,
    )
    evaluate_model(str(p), num_samples=4)
    out_eval = capsys.readouterr().out
    assert "Layers Sampled:       1" in out_eval
    report = evaluate_model_health(str(tmp_path))
    assert report["all_layers_numerically_stable"] is True
    assert report["evaluated_sample_count"] >= 1


def test_e8_1bpw_u4_scales_roundtrip_and_cuda(tmp_path):
    import pytest
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(89)
    model = torch.nn.Sequential(torch.nn.Linear(64, 32))
    p = tmp_path / "e8_1bpw_u4.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="e8_1bpw_ldlq",
        num_shells=2,
        u4_scales=True,
        compress_entropy=True,
    )
    c = WeftModelContainer.load(str(p))
    assert c.e8_layers["0"]["u4_scales"] is True
    layer = c.get_e8_linear("0").eval()
    assert layer.base_1bpw.u4_scales is True
    assert layer.base_1bpw.bs_u8.shape[1] == (layer.base_1bpw.num_blocks + 1) // 2
    assert layer.bits_per_weight() < 5.0

    x = torch.randn(4, 64)
    with torch.no_grad():
        y_cpu = layer(x)
    assert y_cpu.shape == (4, 32)
    assert torch.isfinite(y_cpu).all()

    if torch.cuda.is_available():
        layer_cuda = layer.to("cuda")
        for b in (1, 4):
            xc = torch.randn(b, 64, device="cuda")
            with torch.no_grad():
                y_tri = layer_cuda(xc)
                w_rec = layer_cuda.reconstruct_weight()
                y_ref = torch.nn.functional.linear(xc, w_rec, layer_cuda.base_1bpw.bias)
            torch.testing.assert_close(y_tri, y_ref, atol=1e-2, rtol=1e-2)


def test_e8_u4_scales_packed_roundtrip_and_cuda(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(91)
    model = torch.nn.Sequential(torch.nn.Linear(64, 32))
    p = tmp_path / "e8_u4.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="e8",
        pack_int4=True,
        u4_scales=True,
        compress_entropy=True,
    )
    c = WeftModelContainer.load(str(p))
    assert c.e8_layers["0"]["u4_scales"] is True
    packed = c.get_e8_linear("0", packed_runtime=True).eval()
    unpacked = c.get_e8_linear("0", packed_runtime=False).eval()
    assert packed.u4_scales is True
    assert packed.bs_u8.shape[1] == (packed.num_blocks + 1) // 2

    x = torch.randn(4, 64)
    with torch.no_grad():
        torch.testing.assert_close(packed(x), unpacked(x), atol=1e-4, rtol=1e-4)
    if torch.cuda.is_available():
        packed_c = packed.to("cuda")
        unpacked_c = unpacked.to("cuda")
        for b in (1, 4):
            xc = torch.randn(b, 64, device="cuda")
            with torch.no_grad():
                torch.testing.assert_close(packed_c(xc), unpacked_c(xc), atol=1e-2, rtol=1e-2)


def test_leech24_u4_scales_packed_roundtrip_and_cuda(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(97)
    model = torch.nn.Sequential(torch.nn.Linear(48, 16))
    p = tmp_path / "l24_u4.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="leech24_incoherent",
        num_shells=2,
        pack_int4=True,
        u4_scales=True,
        compress_entropy=True,
    )
    c = WeftModelContainer.load(str(p))
    assert c.e8_layers["0"]["u4_scales"] is True
    packed = c.get_e8_linear("0", packed_runtime=True).eval()
    unpacked = c.get_e8_linear("0", packed_runtime=False).eval()
    assert packed.base_l24.u4_scales is True
    assert packed.base_l24.bs_u8.shape[1] == (packed.base_l24.num_blocks + 1) // 2

    x = torch.randn(4, 48)
    with torch.no_grad():
        torch.testing.assert_close(packed(x), unpacked(x), atol=1e-4, rtol=1e-4)
    if torch.cuda.is_available():
        packed_c = packed.to("cuda")
        unpacked_c = unpacked.to("cuda")
        for b in (1, 4):
            xc = torch.randn(b, 48, device="cuda")
            with torch.no_grad():
                torch.testing.assert_close(packed_c(xc), unpacked_c(xc), atol=1e-2, rtol=1e-2)


def test_leech24_ldlq_quality(tmp_path):
    from weft.converter import convert_model_to_weft
    from weft.format import WeftModelContainer

    torch.manual_seed(101)
    model = torch.nn.Sequential(torch.nn.Linear(72, 24))
    x_cal = torch.randn(128, 72)
    p = tmp_path / "l24_ldlq.weft"
    convert_model_to_weft(
        model.state_dict(),
        {"arch": "test"},
        str(p),
        quant_mode="leech24_ldlq",
        num_shells=2,
        pack_int4=True,
        u4_scales=True,
        calib_inputs={"0": x_cal},
        quant_device="cpu",
    )
    c = WeftModelContainer.load(str(p))
    layer = c.get_e8_linear("0", packed_runtime=True).eval()
    x_test = torch.randn(8, 72)
    with torch.no_grad():
        y_ref = model(x_test)
        y_q = layer(x_test)
        cos = float(torch.nn.functional.cosine_similarity(y_ref.reshape(-1), y_q.reshape(-1), dim=0).item())
    assert cos > 0.96, f"Expected Leech-24 LDLQ 2-shell cos > 0.96, got {cos:.4f}"
