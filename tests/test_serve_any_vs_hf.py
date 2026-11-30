"""
Numerical check of weft/serve_any.py against the HuggingFace reference forward.

Factorization is lossy, so we do NOT compare to the original weights. Instead we
build a tiny HF model, convert it with the real converter, then load the converted
container's *effective* weights (what the served model actually multiplies by) into
a second HF model of the same config. Any remaining difference is serve_any.py's
forward logic (causal mask, RoPE, GQA, norm eps, Gemma 1+w, KV cache).

Run:  python -m pytest tests/test_serve_any_vs_hf.py -q -s
Needs: torch, transformers, pytest.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel

IDS = torch.tensor([[3, 17, 5, 99, 42, 8, 61]])


def _hf(kind):
    torch.manual_seed(0)
    common = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                  rms_norm_eps=1e-5, attn_implementation="eager")
    if kind == "llama":
        cfg = transformers.LlamaConfig(rope_theta=50000.0, tie_word_embeddings=False, **common)
        m = transformers.LlamaForCausalLM(cfg)
    else:
        cfg = transformers.GemmaConfig(head_dim=16, hidden_activation="gelu_pytorch_tanh",
                                       rope_theta=10000.0, **common)
        m = transformers.GemmaForCausalLM(cfg)
    m.eval()
    with torch.no_grad():  # non-trivial norms so (1+w) vs w matters
        for n, p in m.named_parameters():
            if "norm" in n:
                p.add_(0.2 * torch.randn_like(p))
    return m, cfg


def _served_and_reference(kind, tmp_path):
    hf, cfg = _hf(kind)
    sd = {k: v.detach().clone() for k, v in hf.state_dict().items() if k != "lm_head.weight" or kind == "llama"}
    path = str(tmp_path / f"{kind}.weft")
    convert_model_to_weft(sd, cfg.to_dict(), path, base_rank=32, adaptive_rank=False)
    served = UniversalSubBitModel([path])
    ref, _ = _hf(kind)
    ref.load_state_dict(hf.state_dict())
    with torch.no_grad():
        for name, p in ref.named_parameters():
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            layer = served.get_layer(name)
            if layer is not None:  # effective weight of the factorized layer
                p.copy_(layer(torch.eye(layer.in_features)).t())
            elif served.get_dense(name) is not None:
                p.copy_(served.get_dense(name))
    ref.eval()
    return served, ref


@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_logits_match_hf(kind, tmp_path):
    served, ref = _served_and_reference(kind, tmp_path)
    with torch.no_grad():
        ours, _ = served.forward(IDS)
        theirs = ref(IDS).logits
    err = (ours - theirs).abs().max().item()
    agree = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    print(f"[{kind}] max|dlogit|={err:.2e} top-token agreement={agree:.0%}")
    assert err < 1e-3, f"logits differ from HF reference by {err}"
    assert agree == 1.0


@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_causal_and_kv_cache(kind, tmp_path):
    served, _ = _served_and_reference(kind, tmp_path)
    with torch.no_grad():
        full, _ = served.forward(IDS)
        # causality: changing a later token must not change earlier logits
        alt = IDS.clone(); alt[0, -1] = (alt[0, -1] + 1) % 128
        other, _ = served.forward(alt)
        assert torch.allclose(full[:, :-1], other[:, :-1], atol=1e-5)
        # incremental decode with cache equals the full pass
        _, cache = served.forward(IDS[:, :4])
        step, _ = served.forward(IDS[:, 4:], kv_cache=cache)
        assert torch.allclose(full[:, 4:], step, atol=1e-4)
