import torch
from transformers import GPT2Config, GPT2LMHeadModel

from scripts.eval_hf_subbit_quality import _replace_linear_modules
from weft.calibration import capture_model_calib_inputs


def test_hf_subbit_quality_tiny_gpt2_calibrated():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=128, n_positions=32, n_embd=64, n_layer=2, n_head=4)
    fp32 = GPT2LMHeadModel(cfg).eval()
    x = torch.randint(0, 128, (2, 16))
    calib = capture_model_calib_inputs(fp32, [x])
    assert len(calib) > 0

    q_e8 = _replace_linear_modules(fp32, "e8_incoherent", calib_inputs=calib).eval()
    q_sb = _replace_linear_modules(fp32, "subbit", calib_inputs=calib).eval()
    with torch.no_grad():
        l_fp = fp32(x).logits
        l_e8 = q_e8(x).logits
        l_sb = q_sb(x).logits
    assert torch.isfinite(l_e8).all()
    assert torch.isfinite(l_sb).all()
    assert torch.nn.functional.cosine_similarity(l_fp[:, -1, :], l_e8[:, -1, :], dim=-1).mean() > 0.80


def test_tiny_gpt2_leech24_vs_e8():
    from weft.leech_polytope import quantize_linear_leech24
    from weft.e8_polytope import quantize_linear_e8_incoherent

    torch.manual_seed(0)
    W = torch.randn(48, 48)
    x = torch.randn(4, 48)
    y_ref = x @ W.t()
    q_e8 = quantize_linear_e8_incoherent(W)
    q_l24 = quantize_linear_leech24(W)
    cos_e8 = torch.nn.functional.cosine_similarity(q_e8(x).flatten(), y_ref.flatten(), dim=0).item()
    cos_l24 = torch.nn.functional.cosine_similarity(q_l24(x).flatten(), y_ref.flatten(), dim=0).item()
    assert cos_e8 > 0.90 and cos_l24 > 0.90
