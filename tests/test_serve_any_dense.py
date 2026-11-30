"""
End-to-end test: serve a real converted .weft container through weft/serve_any.py.

Regression test for the dense-tensor gap: serve_any read container.tensors but never
container.dense, so a converted container (embeddings, norms and lm_head stored raw as
fp16) could not be served end to end - it raised
"model.embed_tokens.weight not found in the container".

Builds a small HF-style state dict, converts it with the real converter
(weft.converter.convert_model_to_weft), then loads and generates with
UniversalSubBitModel.
"""

import torch

from weft.converter import convert_model_to_weft
from weft.format import WeftModelContainer
from weft.serve_any import UniversalSubBitModel

VOCAB = 128
HIDDEN = 64
INTER = 128
N_LAYERS = 2


def build_state_dict(seed: int = 0, gqa: bool = False, tied_head: bool = False) -> dict:
    g = torch.Generator().manual_seed(seed)
    sd = {"model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, generator=g)}
    kv_dim = HIDDEN // 2 if gqa else HIDDEN
    for l in range(N_LAYERS):
        p = f"model.layers.{l}."
        sd[p + "self_attn.q_proj.weight"] = torch.randn(HIDDEN, HIDDEN, generator=g) * 0.1
        sd[p + "self_attn.k_proj.weight"] = torch.randn(kv_dim, HIDDEN, generator=g) * 0.1
        sd[p + "self_attn.v_proj.weight"] = torch.randn(kv_dim, HIDDEN, generator=g) * 0.1
        sd[p + "self_attn.o_proj.weight"] = torch.randn(HIDDEN, HIDDEN, generator=g) * 0.1
        sd[p + "mlp.gate_proj.weight"] = torch.randn(INTER, HIDDEN, generator=g) * 0.1
        sd[p + "mlp.up_proj.weight"] = torch.randn(INTER, HIDDEN, generator=g) * 0.1
        sd[p + "mlp.down_proj.weight"] = torch.randn(HIDDEN, INTER, generator=g) * 0.1
        sd[p + "input_layernorm.weight"] = 1.0 + 0.1 * torch.randn(HIDDEN, generator=g)
        sd[p + "post_attention_layernorm.weight"] = 1.0 + 0.1 * torch.randn(HIDDEN, generator=g)
    sd["model.norm.weight"] = 1.0 + 0.1 * torch.randn(HIDDEN, generator=g)
    if tied_head:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
    else:
        sd["lm_head.weight"] = torch.randn(VOCAB, HIDDEN, generator=g) * 0.1
    return sd


def convert(tmp_path, name: str, **kwargs) -> str:
    path = str(tmp_path / name)
    convert_model_to_weft(
        build_state_dict(**kwargs),
        {"arch": "test", "tied_head": kwargs.get("tied_head", False)},
        path,
        base_rank=16,
        adaptive_rank=False,
    )
    return path


def test_container_actually_has_dense_entries(tmp_path):
    # Sanity check on the fixture: the converter must route embed/norm/lm_head into
    # container.dense, otherwise this test would pass without exercising the gap.
    path = convert(tmp_path, "m.weft")
    container = WeftModelContainer.load(path)
    assert "model.embed_tokens.weight" in container.dense
    assert "lm_head.weight" in container.dense
    assert "model.norm.weight" in container.dense
    assert "model.layers.0.input_layernorm.weight" in container.dense
    # The converter strips the ".weight" suffix when registering factorized layers.
    assert "model.layers.0.self_attn.q_proj" in container.tensors


def test_serves_converted_container_end_to_end(tmp_path):
    path = convert(tmp_path, "m.weft")
    model = UniversalSubBitModel([path])

    ids = torch.tensor([[5, 17, 42, 99]])
    logits, kv = model.forward(ids)
    assert logits.shape == (1, 4, VOCAB)
    assert torch.isfinite(logits).all()
    assert len(kv) == N_LAYERS

    out = model.generate(ids, max_new_tokens=8)
    assert out.shape == (1, 12)
    assert int(out.min()) >= 0 and int(out.max()) < VOCAB

    summary = model.summary()
    assert summary["dense_tensors"] > 0
    assert summary["detected_transformer_blocks"] == N_LAYERS


def test_dense_embedding_is_really_used(tmp_path):
    # The old fallback derived activations from the token ids alone (a fixed one-hot hash),
    # so two containers with different embedding tables produced identical activations.
    # With the dense lookup, different tables must give different logits.
    a = UniversalSubBitModel([convert(tmp_path, "a.weft", seed=1)])
    b = UniversalSubBitModel([convert(tmp_path, "b.weft", seed=2)])
    ids = torch.tensor([[5, 17, 42, 99]])
    la, _ = a.forward(ids)
    lb, _ = b.forward(ids)
    assert not torch.allclose(la, lb)


def test_norm_weights_affect_output(tmp_path):
    # If the final norm from container.dense were ignored, zeroing it would change nothing.
    path = convert(tmp_path, "m.weft")
    model = UniversalSubBitModel([path])
    ids = torch.tensor([[5, 17, 42, 99]])
    before, _ = model.forward(ids)
    model.dense["model.norm.weight"] = torch.zeros_like(model.dense["model.norm.weight"])
    after, _ = model.forward(ids)
    assert not torch.allclose(before, after)
    assert torch.all(after == 0)


def test_gqa_kv_heads_serve(tmp_path):
    # Converted GQA models (Gemma/Llama style) have K/V projections narrower than Q.
    path = convert(tmp_path, "gqa.weft", gqa=True, seed=3)
    model = UniversalSubBitModel([path])
    ids = torch.tensor([[1, 2, 3]])
    logits, _ = model.forward(ids)
    assert logits.shape == (1, 3, VOCAB)
    assert torch.isfinite(logits).all()


def test_tied_lm_head_alias_serves(tmp_path):
    # Gemma ties lm_head to embed_tokens; the converter records an alias in metadata
    # instead of storing the table twice.
    path = convert(tmp_path, "tied.weft", tied_head=True, seed=4)
    container = WeftModelContainer.load(path)
    assert "lm_head.weight" in container.metadata.get("tied_tensors", {})
    model = UniversalSubBitModel([path])
    assert "lm_head.weight" in model.dense
    ids = torch.tensor([[7, 8]])
    logits, _ = model.forward(ids)
    assert logits.shape == (1, 2, VOCAB)
    assert torch.isfinite(logits).all()
