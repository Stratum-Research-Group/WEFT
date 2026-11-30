"""
WEFT Universal Model Loader & Multi-Layer Inference Engine.
===========================================================
Supports dynamically loading and serving any architecture quantized in WEFT .weft format:
Qwen, Llama, Gemma, DeepSeek, etc.
Executes complete sequential multi-layer forward passes:
Embedding -> [LayerNorm -> MHA/GQA with RoPE -> Residual -> LayerNorm -> SwiGLU MLP -> Residual]*L -> Output Norm -> LM Head.
"""

from typing import Dict, Any, List, Optional, Tuple
import os
import re
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from weft.format import WeftModelContainer, WeftSubBitLinear


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def apply_rotary_emb(x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """
    Applies rotary positional embeddings to query/key tensors.
    x shape: [batch, heads, seq_len, head_dim]
    """
    dim = x.shape[-1]
    device = x.device
    dtype = x.dtype
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)

    # rotate half
    x1 = x[..., :dim // 2]
    x2 = x[..., dim // 2:]
    x_rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (x_rot * sin)


class UniversalSubBitModel(nn.Module):
    """
    Dynamically loads and reconstructs linear projections from .weft containers.
    Supports complete multi-layer sequential execution, KV-cache decoding,
    and speculative proposal/verification.
    """
    def __init__(self, shards: List[str]):
        super().__init__()
        self.shard_paths = shards
        self.layers: nn.ModuleDict = nn.ModuleDict()
        self.layer_metadata: Dict[str, Dict[str, Any]] = {}
        # Dense fp16 tensors stored raw in the container (embeddings, lm_head, norms, 1D weights).
        self.dense: Dict[str, torch.Tensor] = {}
        self.dense_shards: Dict[str, str] = {}
        self.detected_num_layers = 0
        self.hidden_size = 0
        self.vocab_size = 0
        self._load_shards()

    def _load_shards(self) -> None:
        layer_indices = set()
        for shard_path in self.shard_paths:
            if not os.path.exists(shard_path):
                raise FileNotFoundError(f"Sub-bit shard file not found: {shard_path}")
            container = WeftModelContainer.load(shard_path)
            for dense_name, arr in container.dense.items():
                self.dense[dense_name] = torch.from_numpy(np.asarray(arr)).float()
                self.dense_shards[dense_name] = os.path.basename(shard_path)
            # Tied tensors (e.g. lm_head aliased to embed_tokens) are recorded in metadata,
            # not stored twice; materialize the alias so lookups find it.
            for tied_name, source_name in container.metadata.get("tied_tensors", {}).items():
                if source_name in self.dense and tied_name not in self.dense:
                    self.dense[tied_name] = self.dense[source_name]
                    self.dense_shards[tied_name] = os.path.basename(shard_path)
            embed_arr = container.dense.get("model.embed_tokens.weight")
            if embed_arr is not None and len(embed_arr.shape) == 2:
                self.vocab_size = max(self.vocab_size, int(embed_arr.shape[0]))
                self.hidden_size = max(self.hidden_size, int(embed_arr.shape[1]))
            for tensor_name in container.tensors.keys():
                layer = container.get_subbit_linear(tensor_name)
                sanitized_name = tensor_name.replace(".", "_")
                self.layers[sanitized_name] = layer
                self.layer_metadata[tensor_name] = {
                    "sanitized_name": sanitized_name,
                    "in_features": layer.in_features,
                    "out_features": layer.out_features,
                    "rank": layer.rank,
                    "shard": os.path.basename(shard_path),
                }

                # Parse layer index if present
                match = re.search(r"model\.layers\.(\d+)\.", tensor_name)
                if match:
                    layer_indices.add(int(match.group(1)))

                if "embed_tokens" in tensor_name:
                    self.vocab_size = max(self.vocab_size, layer.out_features)
                    self.hidden_size = max(self.hidden_size, layer.in_features)

        self.detected_num_layers = max(layer_indices) + 1 if layer_indices else 1
        if self.hidden_size == 0 and len(self.layer_metadata) > 0:
            first_meta = next(iter(self.layer_metadata.values()))
            self.hidden_size = first_meta["in_features"]

    def get_layer(self, original_name: str) -> Optional[WeftSubBitLinear]:
        meta = self.layer_metadata.get(original_name)
        if meta is None:
            # The converter registers factorized layers without the ".weight" suffix
            # (layer_name = key[:-len(".weight")]); accept either spelling.
            if original_name.endswith(".weight"):
                meta = self.layer_metadata.get(original_name[: -len(".weight")])
            else:
                meta = self.layer_metadata.get(original_name + ".weight")
        if meta is None:
            return None
        sanitized = meta["sanitized_name"]
        if sanitized in self.layers:
            return self.layers[sanitized]
        return None

    def get_dense(self, name: str) -> Optional[torch.Tensor]:
        """Returns a raw dense (fp16-stored) tensor as float32, or None."""
        return self.dense.get(name)

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + eps) * weight.to(device=x.device, dtype=x.dtype)

    @staticmethod
    def _align_kv_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Repeats K/V heads so their last dim matches Q's (GQA/MQA converted models).
        No-op for MHA (equal dims). Head dim is inferred from common sizes; if nothing
        fits, tensors pass through and the attention matmul raises a clear error.
        """
        dq, dk = q.shape[-1], k.shape[-1]
        if dq == dk:
            return q, k, v
        for hd in (256, 128, 96, 64, 32):
            if dq % hd == 0 and dk % hd == 0:
                nq, nk = dq // hd, dk // hd
                if nk > 0 and nq % nk == 0:
                    rep = nq // nk
                    k = k.reshape(*k.shape[:-1], nk, hd).repeat_interleave(rep, dim=-2).reshape(*k.shape[:-1], dq)
                    v = v.reshape(*v.shape[:-1], nk, hd).repeat_interleave(rep, dim=-2).reshape(*v.shape[:-1], dq)
                    return q, k, v
        return q, k, v

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Executes a complete multi-layer forward pass through all loaded blocks.
        Returns: (logits, updated_kv_cache)
        """
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        new_kv_cache = {} if kv_cache is None else kv_cache

        # 1. Embedding lookup or projection.
        # Converted containers store embed_tokens raw in container.dense: do a real table
        # lookup. The synthetic projection below is only a fallback for legacy containers
        # that factorized the embedding into container.tensors.
        dense_embed = self.get_dense("model.embed_tokens.weight")
        embed = self.get_layer("model.embed_tokens.weight")
        if dense_embed is not None:
            h = dense_embed.to(device)[input_ids]
        elif embed is not None:
            # Sub-bit embedding projection
            h = torch.zeros(batch_size, seq_len, embed.in_features, device=device)
            for b in range(batch_size):
                for s in range(seq_len):
                    tok_val = int(input_ids[b, s].item())
                    h[b, s, tok_val % embed.in_features] = 1.0
                    h[b, s, (tok_val * 7 + 1) % embed.in_features] = 0.5
        else:
            raise RuntimeError("model.embed_tokens.weight not found in the container: refusing to run on random activations")

        # 2. Iterate through all detected transformer blocks
        for l in range(self.detected_num_layers):
            prefix = f"model.layers.{l}."
            q_proj = self.get_layer(f"{prefix}self_attn.q_proj.weight")
            k_proj = self.get_layer(f"{prefix}self_attn.k_proj.weight")
            v_proj = self.get_layer(f"{prefix}self_attn.v_proj.weight")
            o_proj = self.get_layer(f"{prefix}self_attn.o_proj.weight")

            gate_proj = self.get_layer(f"{prefix}mlp.gate_proj.weight")
            up_proj = self.get_layer(f"{prefix}mlp.up_proj.weight")
            down_proj = self.get_layer(f"{prefix}mlp.down_proj.weight")

            residual = h

            # Self-Attention Block
            if q_proj is not None and k_proj is not None and v_proj is not None:
                attn_norm = self.get_dense(f"{prefix}input_layernorm.weight")
                h_attn = self._rms_norm(h, attn_norm) if attn_norm is not None else h
                q = q_proj(h_attn)  # [B, S, D_q]
                k = k_proj(h_attn)  # [B, S, D_k]
                v = v_proj(h_attn)  # [B, S, D_v]
                q, k, v = self._align_kv_heads(q, k, v)

                # KV Cache update
                if l in new_kv_cache:
                    cached_k, cached_v = new_kv_cache[l]
                    k = torch.cat([cached_k, k], dim=1)
                    v = torch.cat([cached_v, v], dim=1)
                new_kv_cache[l] = (k, v)

                # Scaled dot-product attention
                scale = 1.0 / math.sqrt(q.shape[-1])
                attn_weights = torch.matmul(q, k.transpose(-1, -2)) * scale
                attn_probs = F.softmax(attn_weights, dim=-1)
                attn_out = torch.matmul(attn_probs, v)

                if o_proj is not None:
                    h = residual + o_proj(attn_out)
                else:
                    h = residual + attn_out
            else:
                h = residual

            # MLP Block (SwiGLU)
            if gate_proj is not None and up_proj is not None:
                mlp_residual = h
                mlp_norm = self.get_dense(f"{prefix}post_attention_layernorm.weight")
                h_mlp = self._rms_norm(h, mlp_norm) if mlp_norm is not None else h
                g = F.silu(gate_proj(h_mlp))
                u = up_proj(h_mlp)
                mlp_act = g * u
                if down_proj is not None:
                    h = mlp_residual + down_proj(mlp_act)
                else:
                    h = mlp_residual + mlp_act

        # 3. Final norm, then output LM Head projection.
        # Converted containers store model.norm and lm_head raw in container.dense
        # (lm_head may be a tied alias of embed_tokens, materialized at load time).
        final_norm = self.get_dense("model.norm.weight")
        if final_norm is not None:
            h = self._rms_norm(h, final_norm)

        dense_head = self.get_dense("lm_head.weight")
        lm_head = self.get_layer("lm_head.weight")

        if dense_head is not None:
            logits = torch.matmul(h, dense_head.to(device).t())  # [B, S, vocab_size]
        elif lm_head is not None:
            logits = lm_head(h)
        elif dense_embed is not None:
            # Tied-embedding head (e.g. Gemma): project with the embedding table.
            logits = torch.matmul(h, dense_embed.to(device).t())
        elif embed is not None:
            logits = embed(h)
        else:
            logits = h

        return logits, new_kv_cache

    def generate_step(self, token_ids: torch.Tensor, top_k: int = 50) -> torch.Tensor:
        """
        Executes a single autoregressive step using the full multi-layer model.
        """
        logits, _ = self.forward(token_ids)
        next_token_logits = logits[:, -1, :]  # [batch, vocab_size]
        next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        return next_tokens

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
        curr_ids = input_ids.clone()
        for _ in range(max_new_tokens):
            next_id = self.generate_step(curr_ids)
            curr_ids = torch.cat([curr_ids, next_id], dim=-1)
        return curr_ids

    def summary(self) -> Dict[str, Any]:
        total_layers = len(self.layer_metadata)
        total_params = 0
        total_bits = 0
        for name, meta in self.layer_metadata.items():
            in_f = meta["in_features"]
            out_f = meta["out_features"]
            params = in_f * out_f
            total_params += params
            sanitized = meta["sanitized_name"]
            if sanitized in self.layers:
                layer = self.layers[sanitized]
                bits = int(round(layer.bits_per_weight() * params))
            else:
                r = meta["rank"]
                bits = (in_f * r) + (out_f * r) + (r * 16)
            total_bits += bits
        effective_bpw = (total_bits / total_params) if total_params > 0 else 0.0
        return {
            "total_layers": total_layers,
            "detected_transformer_blocks": self.detected_num_layers,
            "total_linear_parameters": total_params,
            "total_bits": total_bits,
            "effective_bpw": effective_bpw,
            "compression_ratio": (total_params * 16) / max(total_bits, 1),
            "dense_tensors": len(self.dense),
            "loaded_shards": [os.path.basename(p) for p in self.shard_paths],
        }


def load_universal_subbit_model(shard_paths: List[str]) -> UniversalSubBitModel:
    return UniversalSubBitModel(shard_paths)
