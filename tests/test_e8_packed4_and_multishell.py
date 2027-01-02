import os
import torch
import torch.nn.functional as F

from weft.e8_polytope import quantize_linear_e8
from weft.format import WeftModelContainer


def test_e8_packed_int4_size_reduction_and_multishell_accuracy(tmp_path):
    torch.manual_seed(21)
    W = torch.randn(128, 256) * 0.08
    bias = torch.randn(128) * 0.02

    e8_8bit = quantize_linear_e8(W, bias=bias, num_shells=1, pack_int4=False)
    e8_4bit = quantize_linear_e8(W, bias=bias, num_shells=1, pack_int4=True)
    e8_2shell = quantize_linear_e8(W, bias=bias, num_shells=2, pack_int4=True)

    c8 = WeftModelContainer(metadata={"hidden_size": 256})
    c8.add_e8_linear("layer0.proj", e8_8bit, pack_int4=False)
    p8 = str(tmp_path / "e8_8bit.weft")
    c8.save(p8)

    c4 = WeftModelContainer(metadata={"hidden_size": 256})
    c4.add_e8_linear("layer0.proj", e8_4bit, pack_int4=True)
    p4 = str(tmp_path / "e8_4bit.weft")
    c4.save(p4)

    c2s = WeftModelContainer(metadata={"hidden_size": 256})
    c2s.add_e8_linear("layer0.proj", e8_2shell, pack_int4=True)
    p2s = str(tmp_path / "e8_2shell.weft")
    c2s.save(p2s)

    assert os.path.getsize(p4) < 0.62 * os.path.getsize(p8)
    loaded4 = WeftModelContainer.load(p4).get_e8_linear("layer0.proj")
    loaded2s = WeftModelContainer.load(p2s).get_e8_linear("layer0.proj")

    x = torch.randn(8, 256)
    with torch.no_grad():
        assert torch.allclose(e8_4bit(x), loaded4(x), atol=1e-2)
        assert torch.allclose(e8_2shell(x), loaded2s(x), atol=1e-2)

    cos1 = F.cosine_similarity(W.flatten(), loaded4.reconstruct_weight().flatten(), dim=0).item()
    cos2 = F.cosine_similarity(W.flatten(), loaded2s.reconstruct_weight().flatten(), dim=0).item()
    assert cos1 > 0.96, f"Expected 4-bit E8 cosine > 0.96, got {cos1:.4f}"
    assert cos2 > 0.995 and cos2 > cos1, f"Expected 2-shell 4-bit E8 > 0.995, got {cos2:.5f}"
