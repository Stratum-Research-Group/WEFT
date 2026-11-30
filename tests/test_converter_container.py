"""Container / converter tests that need no model download and no checkpoints."""
import struct

import numpy as np
import pytest
import torch

from weft.converter import convert_model_to_weft, check_reconstruction_norm, factorize_linear_layer
from weft.format import WeftModelContainer, HEADER_STRUCT


def _toy_state():
    torch.manual_seed(0)
    emb = torch.randn(50, 32)
    return {
        "model.embed_tokens.weight": emb,
        "model.layers.0.input_layernorm.weight": torch.rand(32) + 0.5,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32),
        "model.layers.0.self_attn.q_proj.bias": torch.randn(32),
        "model.layers.0.mlp.down_proj.weight": torch.randn(32, 64),
        "model.norm.weight": torch.rand(32) + 0.5,
        "lm_head.weight": emb.clone(),  # tied to embed_tokens
    }


def test_dense_tensors_are_stored_and_tied_head_is_aliased(tmp_path):
    sd = _toy_state()
    path = str(tmp_path / "toy.weft")
    convert_model_to_weft(sd, {"hidden_size": 32, "vocab_size": 50}, path, base_rank=32, adaptive_rank=False)
    c = WeftModelContainer.load(path)
    assert set(c.tensors) == {"model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"}
    assert "model.embed_tokens.weight" in c.dense
    assert "model.layers.0.input_layernorm.weight" in c.dense
    assert "model.norm.weight" in c.dense
    assert "lm_head.weight" not in c.dense
    assert c.metadata["tied_tensors"] == {"lm_head.weight": "model.embed_tokens.weight"}
    np.testing.assert_allclose(c.dense["model.norm.weight"].astype(np.float32),
                               sd["model.norm.weight"].numpy(), atol=2e-3)
    assert c.tensors["model.layers.0.self_attn.q_proj"]["bias"] is not None


def test_untied_head_is_stored_not_dropped(tmp_path):
    sd = _toy_state()
    sd["lm_head.weight"] = torch.randn(50, 32)
    path = str(tmp_path / "untied.weft")
    convert_model_to_weft(sd, {}, path, base_rank=32, adaptive_rank=False)
    assert "lm_head.weight" in WeftModelContainer.load(path).dense


def test_checksum_is_real_and_verified(tmp_path):
    path = str(tmp_path / "toy.weft")
    convert_model_to_weft(_toy_state(), {}, path, base_rank=32, adaptive_rank=False)
    raw = bytearray(open(path, "rb").read())
    (_, _, minor, *_rest) = HEADER_STRUCT.unpack(bytes(raw[: HEADER_STRUCT.size]))
    checksum = HEADER_STRUCT.unpack(bytes(raw[: HEADER_STRUCT.size]))[10]
    assert minor >= 1 and checksum != 0x57454654
    raw[-5] ^= 0xFF  # flip a payload byte
    bad = str(tmp_path / "bad.weft")
    open(bad, "wb").write(bytes(raw))
    with pytest.raises(ValueError, match="checksum"):
        WeftModelContainer.load(bad)


def test_bad_magic_raises_value_error_not_assert(tmp_path):
    path = str(tmp_path / "toy.weft")
    convert_model_to_weft(_toy_state(), {}, path, base_rank=32, adaptive_rank=False)
    raw = bytearray(open(path, "rb").read())
    raw[0:4] = b"NOPE"
    bad = str(tmp_path / "badmagic.weft")
    open(bad, "wb").write(bytes(raw))
    with pytest.raises(ValueError, match="magic"):
        WeftModelContainer.load(bad)


def test_norm_check_rejects_inflated_scales():
    torch.manual_seed(1)
    W = torch.randn(32, 32)
    layer = factorize_linear_layer(W, base_rank=32, adaptive_rank=False)
    assert 0.1 < check_reconstruction_norm("ok", W, layer) < 2.0
    for ph in layer.scale_h:
        ph.data *= 40.0  # scales now disagree with the bitboards
    with pytest.raises(ValueError, match="norm ratio"):
        check_reconstruction_norm("inflated", W, layer)
