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


_ROPE_INV_FREQ_CACHE: Dict[Tuple[int, float, str], torch.Tensor] = {}


def _get_rope_inv_freq(dim: int, theta: float, device: torch.device) -> torch.Tensor:
    key = (dim, float(theta), str(device))
    inv_freq = _ROPE_INV_FREQ_CACHE.get(key)
    if inv_freq is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        _ROPE_INV_FREQ_CACHE[key] = inv_freq
    return inv_freq


def apply_rotary_emb(x: torch.Tensor, seq_len: int, theta: float = 10000.0, offset: int = 0) -> torch.Tensor:
    """
    Rotary positional embeddings (HF rotate-half convention).
    x shape: [batch, heads, seq_len, head_dim]; positions are offset..offset+seq_len-1.
    """
    dim = x.shape[-1]
    device = x.device
    dtype = x.dtype
    inv_freq = _get_rope_inv_freq(dim, theta, device)
    t = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)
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
    def __init__(self, shards: List[str], packed_runtime: bool = False, verify_checksum: bool = True):
        super().__init__()
        self.shard_paths = shards
        self.packed_runtime = packed_runtime
        self.verify_checksum = verify_checksum
        self.layers: nn.ModuleDict = nn.ModuleDict()
        self.layer_metadata: Dict[str, Dict[str, Any]] = {}
        # Dense fp16 tensors stored raw in the container (embeddings, lm_head, norms, 1D weights).
        self.dense: Dict[str, torch.Tensor] = {}
        self.dense_shards: Dict[str, str] = {}
        self.config: Dict[str, Any] = {}
        self._arch_cache = None
        self._layer_specs_cache = None
        self._dense_head_t_cache: Optional[Tuple[torch.device, torch.Tensor]] = None
        self.detected_num_layers = 0
        self.hidden_size = 0
        self.vocab_size = 0
        self._load_shards()

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None or dtype is not None:
            for k, t in list(self.dense.items()):
                if t.is_floating_point():
                    self.dense[k] = t.to(device=device, dtype=dtype, non_blocking=non_blocking)
                elif device is not None:
                    self.dense[k] = t.to(device=device, non_blocking=non_blocking)
        self._layer_specs_cache = None
        self._dense_head_t_cache = None
        return res

    def _load_shards(self) -> None:
        layer_indices = set()
        for shard_path in self.shard_paths:
            if not os.path.exists(shard_path):
                raise FileNotFoundError(f"Sub-bit shard file not found: {shard_path}")
            container = WeftModelContainer.load(
                shard_path,
                keep_packed_embeddings=self.packed_runtime,
                verify_checksum=self.verify_checksum,
            )
            if not self.config:
                self.config = dict(container.metadata)
            for dense_name, arr in container.dense.items():
                np_arr = np.asarray(arr)
                if np_arr.dtype in (np.int8, np.uint8, np.int64):
                    self.dense[dense_name] = torch.from_numpy(np_arr)
                else:
                    self.dense[dense_name] = torch.from_numpy(np_arr).float()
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

            for tensor_name in container.e8_layers.keys():
                layer = container.get_e8_linear(tensor_name, packed_runtime=self.packed_runtime)
                sanitized_name = tensor_name.replace(".", "_")
                self.layers[sanitized_name] = layer
                self.layer_metadata[tensor_name] = {
                    "sanitized_name": sanitized_name,
                    "in_features": layer.in_features,
                    "out_features": layer.out_features,
                    "rank": 0,
                    "quant_mode": "e8_polytope",
                    "shard": os.path.basename(shard_path),
                }
                match = re.search(r"model\.layers\.(\d+)\.", tensor_name)
                if match:
                    layer_indices.add(int(match.group(1)))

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

    # ------------------------------------------------------------------
    # Architecture config (read from the container metadata = HF config.json)
    # ------------------------------------------------------------------
    def _arch(self) -> Dict[str, Any]:
        """Resolved architecture parameters; every default is the Llama/Qwen one."""
        if getattr(self, "_arch_cache", None) is not None:
            return self._arch_cache
        cfg = dict(self.config)
        if isinstance(cfg.get("text_config"), dict):  # multimodal wrappers (Gemma 3/4)
            cfg = {**cfg, **cfg["text_config"]}
        name = " ".join(
            str(x).lower()
            for x in [cfg.get("model_type", ""), cfg.get("architecture", ""), cfg.get("arch", "")]
            + list(cfg.get("architectures", []) or [])
        )
        is_gemma = "gemma" in name
        hidden = int(cfg.get("hidden_size") or self.hidden_size)
        heads = cfg.get("num_attention_heads")
        kv_heads = cfg.get("num_key_value_heads") or heads
        head_dim = cfg.get("head_dim") or (hidden // heads if heads else None)
        act = str(cfg.get("hidden_activation") or cfg.get("hidden_act") or ("gelu_pytorch_tanh" if is_gemma else "silu")).lower()
        qpas = cfg.get("query_pre_attn_scalar")
        self._arch_cache = {
            "is_gemma": is_gemma,
            "hidden": hidden,
            "num_heads": int(heads) if heads else None,
            "num_kv_heads": int(kv_heads) if kv_heads else None,
            "head_dim": int(head_dim) if head_dim else None,
            "rope_theta": float(cfg.get("rope_theta") or 10000.0),
            "eps": float(cfg.get("rms_norm_eps") or 1e-6),
            # Gemma RMSNorm multiplies by (1 + w), Llama/Qwen by w.
            "norm_offset": 1.0 if is_gemma else 0.0,
            "embed_scale": math.sqrt(hidden) if is_gemma else 1.0,
            "gelu": "gelu" in act,
            "attn_scale": (float(qpas) ** -0.5) if qpas else None,
            "from_config": heads is not None,
        }
        return self._arch_cache

    def _heads(self, q_dim: int, k_dim: int) -> Tuple[int, int, int]:
        """(num_heads, num_kv_heads, head_dim). Uses config; falls back to shape inference."""
        a = self._arch()
        hd = a["head_dim"]
        nh, nkv = a["num_heads"], a["num_kv_heads"]
        if hd and nh and nkv and nh * hd == q_dim and nkv * hd == k_dim:
            return nh, nkv, hd
        for hd in (256, 128, 96, 64, 32):  # no/unsuitable config: infer from shapes
            if q_dim % hd == 0 and k_dim % hd == 0 and (q_dim // hd) % (k_dim // hd) == 0:
                return q_dim // hd, k_dim // hd, hd
        raise RuntimeError(f"cannot infer head layout for q_dim={q_dim}, k_dim={k_dim}; config lacks num_attention_heads/head_dim")

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.get_dense(name)
        if w is None:
            return x
        a = self._arch()
        return self._rms_norm(x, w + a["norm_offset"], a["eps"])

    def _norm_w(self, x: torch.Tensor, w: Optional[torch.Tensor], eps: float, norm_offset: float) -> torch.Tensor:
        if w is None:
            return x
        if w.device != x.device:
            w = w.to(device=x.device)
        if norm_offset != 0.0:
            w = w + norm_offset
        return self._rms_norm(x, w, eps)

    def _get_layer_specs(self) -> List[Tuple[Any, ...]]:
        if self._layer_specs_cache is not None:
            return self._layer_specs_cache
        specs = []
        for l in range(self.detected_num_layers):
            prefix = f"model.layers.{l}."
            four_norm = self.get_dense(f"{prefix}pre_feedforward_layernorm.weight") is not None
            pre_mlp = f"{prefix}pre_feedforward_layernorm.weight" if four_norm else f"{prefix}post_attention_layernorm.weight"
            specs.append((
                self.get_layer(f"{prefix}self_attn.q_proj.weight"),
                self.get_layer(f"{prefix}self_attn.k_proj.weight"),
                self.get_layer(f"{prefix}self_attn.v_proj.weight"),
                self.get_layer(f"{prefix}self_attn.o_proj.weight"),
                self.get_layer(f"{prefix}mlp.gate_proj.weight"),
                self.get_layer(f"{prefix}mlp.up_proj.weight"),
                self.get_layer(f"{prefix}mlp.down_proj.weight"),
                four_norm,
                self.get_dense(f"{prefix}input_layernorm.weight"),
                self.get_dense(f"{prefix}self_attn.q_norm.weight"),
                self.get_dense(f"{prefix}self_attn.k_norm.weight"),
                self.get_dense(f"{prefix}post_attention_layernorm.weight") if four_norm else None,
                self.get_dense(pre_mlp),
                self.get_dense(f"{prefix}post_feedforward_layernorm.weight") if four_norm else None,
            ))
        self._layer_specs_cache = specs
        return specs

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        trace: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Complete multi-layer forward pass with causal attention, RoPE, config-driven
        norm eps / head layout, and Gemma (1+w) norms. Returns (logits, kv_cache).
        kv_cache holds un-repeated K/V per layer, shape [B, kv_heads, T, head_dim],
        with RoPE already applied; pass it back with only the NEW tokens as input_ids.
        """
        a = self._arch()
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        new_kv_cache = {} if kv_cache is None else kv_cache
        past = 0
        if new_kv_cache:
            past = int(next(iter(new_kv_cache.values()))[0].shape[2])

        dense_embed = self.get_dense("model.embed_tokens.weight")
        embed = self.get_layer("model.embed_tokens.weight")
        if dense_embed is not None:
            i4_scale = self.get_dense("model.embed_tokens.weight.__i4scale__")
            i8_scale = self.get_dense("model.embed_tokens.weight.__i8scale__")
            if i4_scale is not None:
                i4_shape = self.get_dense("model.embed_tokens.weight.__i4shape__")
                cols = int(i4_shape[1].item())
                idx_embed = input_ids.to(dense_embed.device)
                packed_rows = dense_embed.view(-1, cols // 2)[idx_embed]
                lo = ((packed_rows & 0x0F).to(torch.int8) << 4) >> 4
                hi = (((packed_rows >> 4) & 0x0F).to(torch.int8) << 4) >> 4
                q_rows = torch.stack([lo, hi], dim=-1).reshape(*input_ids.shape, cols).to(device=device, dtype=torch.float32)
                s_rows = i4_scale.to(device=device, dtype=torch.float32)[input_ids]
                h = (q_rows * s_rows) * a["embed_scale"]
            elif i8_scale is not None:
                q_rows = (dense_embed if dense_embed.device == device else dense_embed.to(device))[input_ids].float()
                s_rows = (i8_scale if i8_scale.device == device else i8_scale.to(device))[input_ids].float()
                h = (q_rows * s_rows) * a["embed_scale"]
            else:
                emb_dev = dense_embed if dense_embed.device == device else dense_embed.to(device)
                h = emb_dev[input_ids] * a["embed_scale"]
        elif embed is not None:
            # FIX 11: Genuine weight-row gather from reconstructed embedding matrix (never two-hot synthetic)
            h = embed.reconstruct_weight().to(device)[input_ids] * a["embed_scale"]
        else:
            raise RuntimeError("model.embed_tokens.weight not found in the container: refusing to run on random activations")

        if trace is not None:  # optional per-stage dump (used by scripts/export_layer_bundle.py)
            trace["embed"] = h.detach().clone()
        # causal mask: query i (absolute past+i) sees keys 0..past+i; seq_len==1 sees all past+1 keys
        total = past + seq_len
        mask = None if seq_len == 1 else torch.ones(seq_len, total, dtype=torch.bool, device=device).tril(diagonal=past)

        eps = a["eps"]
        norm_offset = a["norm_offset"]
        rope_theta = a["rope_theta"]
        use_gelu = a["gelu"]
        attn_scale_cfg = a["attn_scale"]

        for l, (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
                four_norm, in_norm_w, qn, kn, post_attn_norm_w, pre_mlp_norm_w, post_mlp_norm_w) in enumerate(self._get_layer_specs()):
            residual = h
            if q_proj is not None and k_proj is not None and v_proj is not None:
                h_attn = self._norm_w(h, in_norm_w, eps, norm_offset)
                q = q_proj(h_attn)
                k = k_proj(h_attn)
                v = v_proj(h_attn)
                nh, nkv, hd = self._heads(q.shape[-1], k.shape[-1])
                q = q.view(batch_size, seq_len, nh, hd).transpose(1, 2)
                k = k.view(batch_size, seq_len, nkv, hd).transpose(1, 2)
                v = v.view(batch_size, seq_len, nkv, hd).transpose(1, 2)
                if qn is not None:
                    q = self._norm_w(q, qn, eps, norm_offset)
                if kn is not None:
                    k = self._norm_w(k, kn, eps, norm_offset)
                q = apply_rotary_emb(q, seq_len, rope_theta, past)
                k = apply_rotary_emb(k, seq_len, rope_theta, past)

                if l in new_kv_cache:
                    ck, cv = new_kv_cache[l]
                    k = torch.cat([ck, k], dim=2)
                    v = torch.cat([cv, v], dim=2)
                new_kv_cache[l] = (k, v)

                rep = nh // nkv
                kk = k.repeat_interleave(rep, dim=1) if rep > 1 else k
                vv = v.repeat_interleave(rep, dim=1) if rep > 1 else v
                scale = attn_scale_cfg or (1.0 / math.sqrt(hd))
                w = torch.matmul(q, kk.transpose(-1, -2)) * scale
                if mask is not None:
                    w = w.masked_fill(~mask, float("-inf"))
                attn_out = torch.matmul(F.softmax(w, dim=-1), vv)
                attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, nh * hd)
                attn_out = o_proj(attn_out) if o_proj is not None else attn_out
                if four_norm:
                    attn_out = self._norm_w(attn_out, post_attn_norm_w, eps, norm_offset)
                h = residual + attn_out
            else:
                h = residual

            if trace is not None:
                trace[f"layer{l}.attn"] = h.detach().clone()
            if gate_proj is not None and up_proj is not None:
                mlp_residual = h
                h_mlp = self._norm_w(h, pre_mlp_norm_w, eps, norm_offset)
                gp = gate_proj(h_mlp)
                g = F.gelu(gp, approximate="tanh") if use_gelu else F.silu(gp)
                mlp_out = g * up_proj(h_mlp)
                mlp_out = down_proj(mlp_out) if down_proj is not None else mlp_out
                if four_norm:
                    mlp_out = self._norm_w(mlp_out, post_mlp_norm_w, eps, norm_offset)
                h = mlp_residual + mlp_out
            if trace is not None:
                trace[f"layer{l}.out"] = h.detach().clone()

        h = self._norm_w(h, self.get_dense("model.norm.weight"), eps, norm_offset)
        if trace is not None:
            trace["final_norm"] = h.detach().clone()

        dense_head = self.get_dense("lm_head.weight")
        lm_head = self.get_layer("lm_head.weight")
        if dense_head is not None:
            if self._dense_head_t_cache is None or self._dense_head_t_cache[0] != device:
                self._dense_head_t_cache = (device, dense_head.to(device).t().contiguous())
            logits = torch.matmul(h, self._dense_head_t_cache[1])
        elif lm_head is not None:
            logits = lm_head(h)
        elif dense_embed is not None:
            if self._dense_head_t_cache is None or self._dense_head_t_cache[0] != device:
                self._dense_head_t_cache = (device, dense_embed.to(device).t().contiguous())
            logits = torch.matmul(h, self._dense_head_t_cache[1])
        elif embed is not None:
            logits = embed(h)
        else:
            logits = h
        if trace is not None:
            trace["logits"] = logits.detach().clone()
        return logits, new_kv_cache

    @torch.inference_mode()
    def generate_step(self, token_ids: torch.Tensor, top_k: int = 50) -> torch.Tensor:
        """
        Executes a single autoregressive step using the full multi-layer model.
        """
        logits, _ = self.forward(token_ids)
        next_token_logits = logits[:, -1, :]  # [batch, vocab_size]
        next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        return next_tokens

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
        curr_ids = input_ids.clone()
        kv_cache = None
        next_input = curr_ids
        for _ in range(max_new_tokens):
            logits, kv_cache = self.forward(next_input, kv_cache=kv_cache)
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, next_id], dim=-1)
            next_input = next_id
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


def load_universal_subbit_model(shard_paths: List[str], packed_runtime: bool = False) -> UniversalSubBitModel:
    return UniversalSubBitModel(shard_paths, packed_runtime=packed_runtime)
