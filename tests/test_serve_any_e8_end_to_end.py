import math
import torch
import torch.nn.functional as F

from weft.converter import convert_model_to_weft
from weft.serve_any import UniversalSubBitModel, apply_rotary_emb


def _build_tiny_llama_state_dict(vocab=64, hidden=64, inter=128, nh=4, nkv=2, hd=16, n_layers=2):
    torch.manual_seed(7)
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden) * 0.1,
        "model.norm.weight": torch.ones(hidden) + torch.randn(hidden) * 0.05,
        "lm_head.weight": torch.randn(vocab, hidden) * 0.1,
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        sd[f"{p}input_layernorm.weight"] = torch.ones(hidden) + torch.randn(hidden) * 0.05
        sd[f"{p}post_attention_layernorm.weight"] = torch.ones(hidden) + torch.randn(hidden) * 0.05
        sd[f"{p}self_attn.q_proj.weight"] = torch.randn(nh * hd, hidden) * 0.1
        sd[f"{p}self_attn.k_proj.weight"] = torch.randn(nkv * hd, hidden) * 0.1
        sd[f"{p}self_attn.v_proj.weight"] = torch.randn(nkv * hd, hidden) * 0.1
        sd[f"{p}self_attn.o_proj.weight"] = torch.randn(hidden, nh * hd) * 0.1
        sd[f"{p}mlp.gate_proj.weight"] = torch.randn(inter, hidden) * 0.1
        sd[f"{p}mlp.up_proj.weight"] = torch.randn(inter, hidden) * 0.1
        sd[f"{p}mlp.down_proj.weight"] = torch.randn(hidden, inter) * 0.1
    cfg = {
        "model_type": "llama",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": n_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    return sd, cfg


def _fp32_reference_forward(sd, cfg, input_ids):
    eps = cfg["rms_norm_eps"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    B, T = input_ids.shape
    h = sd["model.embed_tokens.weight"][input_ids]
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        res = h
        hn = h * torch.rsqrt(torch.mean(h ** 2, dim=-1, keepdim=True) + eps) * sd[f"{p}input_layernorm.weight"]
        q = F.linear(hn, sd[f"{p}self_attn.q_proj.weight"]).view(B, T, nh, hd).transpose(1, 2)
        k = F.linear(hn, sd[f"{p}self_attn.k_proj.weight"]).view(B, T, nkv, hd).transpose(1, 2)
        v = F.linear(hn, sd[f"{p}self_attn.v_proj.weight"]).view(B, T, nkv, hd).transpose(1, 2)
        q = apply_rotary_emb(q, T, cfg["rope_theta"])
        k = apply_rotary_emb(k, T, cfg["rope_theta"])
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(hd)
        w = w.masked_fill(~mask, float("-inf"))
        ao = torch.matmul(F.softmax(w, dim=-1), v).transpose(1, 2).reshape(B, T, nh * hd)
        h = res + F.linear(ao, sd[f"{p}self_attn.o_proj.weight"])

        res = h
        hn = h * torch.rsqrt(torch.mean(h ** 2, dim=-1, keepdim=True) + eps) * sd[f"{p}post_attention_layernorm.weight"]
        gp = F.linear(hn, sd[f"{p}mlp.gate_proj.weight"])
        up = F.linear(hn, sd[f"{p}mlp.up_proj.weight"])
        h = res + F.linear(F.silu(gp) * up, sd[f"{p}mlp.down_proj.weight"])

    h = h * torch.rsqrt(torch.mean(h ** 2, dim=-1, keepdim=True) + eps) * sd["model.norm.weight"]
    return F.linear(h, sd["lm_head.weight"])


def test_serve_any_e8_container_matches_fp32_reference_and_kv_cache(tmp_path):
    sd, cfg = _build_tiny_llama_state_dict()
    weft_path = str(tmp_path / "tiny_e8.weft")
    convert_model_to_weft(sd, cfg, weft_path, quant_mode="e8")

    model = UniversalSubBitModel([weft_path])
    input_ids = torch.tensor([[1, 5, 17, 42, 9]])
    with torch.no_grad():
        logits_e8, _ = model.forward(input_ids)
        logits_ref = _fp32_reference_forward(sd, cfg, input_ids)

    cos = F.cosine_similarity(logits_e8[:, -1, :].flatten(), logits_ref[:, -1, :].flatten(), dim=0).item()
    assert cos > 0.97, f"Expected E8 2-layer transformer logits cosine > 0.97, got {cos:.4f}"

    # Verify incremental KV cache decoding matches full prefill
    with torch.no_grad():
        _, kv = model.forward(input_ids[:, :4])
        logits_inc, _ = model.forward(input_ids[:, 4:], kv_cache=kv)
    max_kv_diff = (logits_e8[:, -1, :] - logits_inc[:, -1, :]).abs().max().item()
    assert max_kv_diff < 1e-4, f"Incremental KV cache mismatch: {max_kv_diff}"
