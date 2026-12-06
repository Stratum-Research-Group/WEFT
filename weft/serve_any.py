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

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _try_triton_rms_norm(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    norm_offset: float,
) -> Optional[torch.Tensor]:
    if not (_HAS_TRITON and x.is_cuda):
        return None
    D = x.shape[-1]
    if D > 8192:
        return None
    if not hasattr(_try_triton_rms_norm, "_kernel"):
        @triton.jit
        def _rms_norm_kernel(x_ptr, w_ptr, out_ptr, D, eps, norm_offset, BLOCK_D: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK_D)
            mask = offs < D
            xv = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + norm_offset
            var = tl.sum(xv * xv, axis=0) / D
            rstd = tl.rsqrt(var + eps)
            tl.store(out_ptr + row * D + offs, xv * rstd * wv, mask=mask)
        _try_triton_rms_norm._kernel = _rms_norm_kernel

    x_2d = x.reshape(-1, D)
    xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    wc = w if (w.is_contiguous() and w.device == x.device) else w.to(device=x.device).contiguous()
    out = torch.empty_like(xc)
    BLOCK_D = triton.next_power_of_2(D)
    _try_triton_rms_norm._kernel[(xc.shape[0],)](
        xc, wc, out, D, float(eps), float(norm_offset), BLOCK_D=BLOCK_D,
    )
    return out.reshape(x.shape)


def _try_triton_residual_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    norm_offset: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not (_HAS_TRITON and residual.is_cuda and residual.shape == delta.shape):
        return None
    D = residual.shape[-1]
    if D > 8192:
        return None
    if not hasattr(_try_triton_residual_rms_norm, "_kernel"):
        @triton.jit
        def _res_rms_norm_kernel(res_ptr, d_ptr, w_ptr, h_out_ptr, norm_out_ptr, D, eps, norm_offset, BLOCK_D: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK_D)
            mask = offs < D
            rv = tl.load(res_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            dv = tl.load(d_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            hv = rv + dv
            tl.store(h_out_ptr + row * D + offs, hv, mask=mask)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + norm_offset
            var = tl.sum(hv * hv, axis=0) / D
            rstd = tl.rsqrt(var + eps)
            tl.store(norm_out_ptr + row * D + offs, hv * rstd * wv, mask=mask)
        _try_triton_residual_rms_norm._kernel = _res_rms_norm_kernel

    rc = residual.reshape(-1, D)
    rc = rc if rc.is_contiguous() else rc.contiguous()
    dc = delta.reshape(-1, D)
    dc = dc if dc.is_contiguous() else dc.contiguous()
    wc = w if (w.is_contiguous() and w.device == residual.device) else w.to(device=residual.device).contiguous()
    h_out = torch.empty_like(rc)
    norm_out = torch.empty_like(rc)
    BLOCK_D = triton.next_power_of_2(D)
    _try_triton_residual_rms_norm._kernel[(rc.shape[0],)](
        rc, dc, wc, h_out, norm_out, D, float(eps), float(norm_offset), BLOCK_D=BLOCK_D,
    )
    return h_out.reshape(residual.shape), norm_out.reshape(residual.shape)


def _try_triton_gated_mlp(
    gate: torch.Tensor,
    up: torch.Tensor,
    use_gelu: bool,
) -> Optional[torch.Tensor]:
    if not (_HAS_TRITON and gate.is_cuda and gate.shape == up.shape):
        return None
    if not hasattr(_try_triton_gated_mlp, "_kernel"):
        @triton.jit
        def _gated_mlp_kernel(g_ptr, u_ptr, out_ptr, N, USE_GELU: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < N
            gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            uv = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if USE_GELU:
                # tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                k = 0.7978845608028654 * (gv + 0.044715 * gv * gv * gv)
                e2 = tl.exp(2.0 * tl.clamp(k, -10.0, 10.0))
                act = 0.5 * gv * (1.0 + (e2 - 1.0) / (e2 + 1.0))
            else:
                act = gv * tl.sigmoid(gv)
            tl.store(out_ptr + offs, act * uv, mask=mask)
        _try_triton_gated_mlp._kernel = _gated_mlp_kernel

    gc = gate if gate.is_contiguous() else gate.contiguous()
    uc = up if up.is_contiguous() else up.contiguous()
    out = torch.empty_like(gc)
    N = gc.numel()
    BLOCK = 1024
    _try_triton_gated_mlp._kernel[(triton.cdiv(N, BLOCK),)](
        gc, uc, out, N, USE_GELU=use_gelu, BLOCK=BLOCK,
    )
    return out


def _try_triton_i4_embed(
    input_ids: torch.Tensor,
    packed_embed: torch.Tensor,
    i4_scale: torch.Tensor,
    cols: int,
    embed_scale: float,
) -> Optional[torch.Tensor]:
    if not (_HAS_TRITON and input_ids.is_cuda):
        return None
    if not hasattr(_try_triton_i4_embed, "_kernel"):
        @triton.jit
        def _i4_embed_kernel(ids_ptr, emb_ptr, scale_ptr, out_ptr, cols, half_cols, scale_cols, embed_scale, BLOCK: tl.constexpr):
            tok = tl.program_id(0)
            c_blk = tl.program_id(1)
            row_id = tl.load(ids_ptr + tok).to(tl.int64)
            c_offs = c_blk * BLOCK + tl.arange(0, BLOCK)
            c_mask = c_offs < cols
            byte_idx = c_offs // 2
            packed = tl.load(emb_ptr + row_id * half_cols + byte_idx, mask=c_mask, other=0).to(tl.int32)
            shift = (c_offs & 1) * 4
            nib = (((packed >> shift) & 0x0F) << 28) >> 28
            s_idx = tl.where(scale_cols == 1, 0, c_offs)
            sv = tl.load(scale_ptr + row_id * scale_cols + s_idx, mask=c_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + tok * cols + c_offs, nib.to(tl.float32) * sv * embed_scale, mask=c_mask)
        _try_triton_i4_embed._kernel = _i4_embed_kernel

    ids_flat = input_ids.reshape(-1).contiguous()
    emb_dev = packed_embed if (packed_embed.is_contiguous() and packed_embed.device == input_ids.device) else packed_embed.to(input_ids.device).contiguous()
    s_dev = i4_scale if (i4_scale.is_contiguous() and i4_scale.device == input_ids.device) else i4_scale.to(input_ids.device).contiguous()
    scale_cols = int(s_dev.numel() // s_dev.shape[0]) if s_dev.ndim >= 2 else 1
    out = torch.empty((ids_flat.shape[0], cols), device=input_ids.device, dtype=torch.float32)
    BLOCK = 256
    _try_triton_i4_embed._kernel[(ids_flat.shape[0], triton.cdiv(cols, BLOCK))](
        ids_flat, emb_dev, s_dev, out, cols, cols // 2, scale_cols, float(embed_scale), BLOCK=BLOCK,
    )
    return out.reshape(*input_ids.shape, cols)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


_ROPE_TABLE_CACHE: Dict[Tuple[int, float, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_rope_cos_sin(
    dim: int,
    theta: float,
    needed_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (dim, float(theta), str(device), dtype)
    cached = _ROPE_TABLE_CACHE.get(key)
    if cached is not None and cached[0].shape[0] >= needed_len:
        return cached
    max_pos = max(512, needed_len)
    if cached is not None:
        max_pos = max(max_pos, cached[0].shape[0] * 2)
    with torch.inference_mode(False), torch.no_grad():
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        t = torch.arange(0, max_pos, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_t = emb.cos().to(dtype)
        sin_t = emb.sin().to(dtype)
    _ROPE_TABLE_CACHE[key] = (cos_t, sin_t)
    return cos_t, sin_t


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    dim = x.shape[-1]
    x1 = x[..., :dim // 2]
    x2 = x[..., dim // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x: torch.Tensor, seq_len: int, theta: float = 10000.0, offset: int = 0) -> torch.Tensor:
    """
    Rotary positional embeddings (HF rotate-half convention).
    x shape: [batch, heads, seq_len, head_dim]; positions are offset..offset+seq_len-1.
    """
    cos_t, sin_t = _get_rope_cos_sin(x.shape[-1], theta, offset + seq_len, x.device, x.dtype)
    cos = cos_t[offset:offset + seq_len]
    sin = sin_t[offset:offset + seq_len]
    return (x * cos) + (_rotate_half(x) * sin)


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
        self._i4_cols: Optional[int] = None
        self._cuda_graph_cache: Dict[Tuple[int, int, str, torch.dtype], Dict[str, Any]] = {}
        self.detected_num_layers = 0
        self.hidden_size = 0
        self.vocab_size = 0
        self._load_shards()

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None or dtype is not None:
            for k, t in list(self.dense.items()):
                # Keep oversized auxiliary embedding tables (e.g. Gemma 4 embed_tokens_per_layer) on CPU
                if device is not None and torch.device(device).type == "cuda" and "embed_tokens_per_layer" in k:
                    continue
                if t.is_floating_point():
                    target_dt = t.dtype if (dtype is None and t.ndim >= 2 and t.numel() > 10_000_000) else dtype
                    self.dense[k] = t.to(device=device, dtype=target_dt, non_blocking=non_blocking)
                elif device is not None:
                    self.dense[k] = t.to(device=device, non_blocking=non_blocking)
        self._layer_specs_cache = None
        self._dense_head_t_cache = None
        self._cuda_graph_cache.clear()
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
                elif np_arr.ndim >= 2 and np_arr.size > 10_000_000:
                    # Keep large 2D dense tables (vocab embeddings / lm_head) in native fp16 to halve RAM/VRAM
                    self.dense[dense_name] = torch.from_numpy(np_arr).half()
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
        y = _try_triton_rms_norm(x, w, eps, norm_offset)
        if y is not None:
            return y
        if w.device != x.device:
            w = w.to(device=x.device)
        if norm_offset != 0.0:
            w = w + norm_offset
        return self._rms_norm(x, w, eps)

    def _residual_norm_w(
        self,
        residual: torch.Tensor,
        delta: torch.Tensor,
        w: Optional[torch.Tensor],
        eps: float,
        norm_offset: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if w is not None:
            fused = _try_triton_residual_rms_norm(residual, delta, w, eps, norm_offset)
            if fused is not None:
                return fused
        h = residual + delta
        return h, self._norm_w(h, w, eps, norm_offset)

    @staticmethod
    def _gated_mlp(gate: torch.Tensor, up: torch.Tensor, use_gelu: bool) -> torch.Tensor:
        y = _try_triton_gated_mlp(gate, up, use_gelu)
        if y is not None:
            return y
        g = F.gelu(gate, approximate="tanh") if use_gelu else F.silu(gate)
        return g * up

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
        last_only: bool = False,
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

        h = self._embed_tokens(input_ids)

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

        specs = self._get_layer_specs()
        num_specs = len(specs)
        final_norm_w = self.get_dense("model.norm.weight")
        h_attn_pre = None
        for l, (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
                four_norm, in_norm_w, qn, kn, post_attn_norm_w, pre_mlp_norm_w, post_mlp_norm_w) in enumerate(specs):
            residual = h
            h_mlp_pre = None
            if q_proj is not None and k_proj is not None and v_proj is not None:
                h_attn = h_attn_pre if h_attn_pre is not None else self._norm_w(h, in_norm_w, eps, norm_offset)
                h_attn_pre = None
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
                scale = attn_scale_cfg or (1.0 / math.sqrt(hd))
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, scale=scale, enable_gqa=(rep > 1),
                )
                attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, nh * hd)
                attn_out = o_proj(attn_out) if o_proj is not None else attn_out
                if four_norm:
                    attn_out = self._norm_w(attn_out, post_attn_norm_w, eps, norm_offset)
                    h = residual + attn_out
                elif gate_proj is not None and up_proj is not None:
                    h, h_mlp_pre = self._residual_norm_w(residual, attn_out, pre_mlp_norm_w, eps, norm_offset)
                else:
                    h = residual + attn_out
            else:
                h = residual

            if trace is not None:
                trace[f"layer{l}.attn"] = h.detach().clone()
            if gate_proj is not None and up_proj is not None:
                mlp_residual = h
                h_mlp = h_mlp_pre if h_mlp_pre is not None else self._norm_w(h, pre_mlp_norm_w, eps, norm_offset)
                gp = gate_proj(h_mlp)
                mlp_out = self._gated_mlp(gp, up_proj(h_mlp), use_gelu)
                mlp_out = down_proj(mlp_out) if down_proj is not None else mlp_out
                if four_norm:
                    mlp_out = self._norm_w(mlp_out, post_mlp_norm_w, eps, norm_offset)
                    h = mlp_residual + mlp_out
                    h_attn_pre = None
                elif l + 1 < num_specs and specs[l + 1][0] is not None:
                    h, h_attn_pre = self._residual_norm_w(mlp_residual, mlp_out, specs[l + 1][8], eps, norm_offset)
                elif l + 1 == num_specs and not (last_only and trace is None and mlp_residual.shape[1] > 1):
                    h, h_attn_pre = self._residual_norm_w(mlp_residual, mlp_out, final_norm_w, eps, norm_offset)
                else:
                    h = mlp_residual + mlp_out
                    h_attn_pre = None
            else:
                h_attn_pre = None
            if trace is not None:
                trace[f"layer{l}.out"] = h.detach().clone()

        if last_only and trace is None and h.shape[1] > 1:
            h = h[:, -1:, :]
            h_attn_pre = None
        h = h_attn_pre if h_attn_pre is not None else self._norm_w(h, final_norm_w, eps, norm_offset)
        if trace is not None:
            trace["final_norm"] = h.detach().clone()

        logits = self._lm_head_logits(h)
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

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        a = self._arch()
        device = input_ids.device
        dense_embed = self.get_dense("model.embed_tokens.weight")
        embed = self.get_layer("model.embed_tokens.weight")
        if dense_embed is not None:
            i4_scale = self.get_dense("model.embed_tokens.weight.__i4scale__")
            i8_scale = self.get_dense("model.embed_tokens.weight.__i8scale__")
            if i4_scale is not None:
                if self._i4_cols is None:
                    i4_shape = self.get_dense("model.embed_tokens.weight.__i4shape__")
                    self._i4_cols = int(i4_shape[1].item())
                cols = self._i4_cols
                y_triton = _try_triton_i4_embed(input_ids, dense_embed, i4_scale, cols, a["embed_scale"])
                if y_triton is not None:
                    return y_triton
                emb_dev = dense_embed if dense_embed.device == device else dense_embed.to(device)
                packed_rows = emb_dev.view(-1, cols // 2)[input_ids]
                lo = ((packed_rows & 0x0F).to(torch.int8) << 4) >> 4
                hi = (((packed_rows >> 4) & 0x0F).to(torch.int8) << 4) >> 4
                q_rows = torch.stack([lo, hi], dim=-1).reshape(*input_ids.shape, cols).to(dtype=torch.float32)
                s_dev = i4_scale if i4_scale.device == device else i4_scale.to(device)
                s_rows = s_dev.to(dtype=torch.float32)[input_ids]
                return (q_rows * s_rows) * a["embed_scale"]
            if i8_scale is not None:
                q_rows = (dense_embed if dense_embed.device == device else dense_embed.to(device))[input_ids].float()
                s_rows = (i8_scale if i8_scale.device == device else i8_scale.to(device))[input_ids].float()
                return (q_rows * s_rows) * a["embed_scale"]
            rows_out = dense_embed[input_ids] if dense_embed.device == device else dense_embed[input_ids.to(dense_embed.device)].to(device=device)
            return rows_out.to(dtype=torch.float32) * a["embed_scale"]
        if embed is not None:
            return embed.reconstruct_weight().to(device)[input_ids] * a["embed_scale"]
        raise RuntimeError("model.embed_tokens.weight not found in the container: refusing to run on random activations")

    def _lm_head_logits(self, h: torch.Tensor) -> torch.Tensor:
        device = h.device
        dense_head = self.get_dense("lm_head.weight")
        lm_head = self.get_layer("lm_head.weight")
        if dense_head is not None:
            if self._dense_head_t_cache is None or self._dense_head_t_cache[0] != device:
                head_dtype = torch.float16 if device.type == "cuda" else h.dtype
                self._dense_head_t_cache = (device, dense_head.to(device=device, dtype=head_dtype).t().contiguous())
            wt = self._dense_head_t_cache[1]
            return torch.matmul(h.to(wt.dtype), wt).to(h.dtype)
        if lm_head is not None:
            return lm_head(h)
        dense_embed = self.get_dense("model.embed_tokens.weight")
        if dense_embed is not None:
            if self._dense_head_t_cache is None or self._dense_head_t_cache[0] != device:
                head_dtype = torch.float16 if device.type == "cuda" else h.dtype
                self._dense_head_t_cache = (device, dense_embed.to(device=device, dtype=head_dtype).t().contiguous())
            wt = self._dense_head_t_cache[1]
            return torch.matmul(h.to(wt.dtype), wt).to(h.dtype)
        embed = self.get_layer("model.embed_tokens.weight")
        if embed is not None:
            return embed(h)
        return h

    def _forward_static_decode(
        self,
        token_id: torch.Tensor,
        k_bufs: List[torch.Tensor],
        v_bufs: List[torch.Tensor],
        pos_t: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape single-token decode step suitable for CUDA Graph capture."""
        a = self._arch()
        batch_size = token_id.shape[0]
        h = self._embed_tokens(token_id)
        eps = a["eps"]
        norm_offset = a["norm_offset"]
        use_gelu = a["gelu"]
        attn_scale_cfg = a["attn_scale"]
        cos_pos = cos_table.index_select(0, pos_t).view(1, 1, 1, -1)
        sin_pos = sin_table.index_select(0, pos_t).view(1, 1, 1, -1)

        specs = self._get_layer_specs()
        num_specs = len(specs)
        final_norm_w = self.get_dense("model.norm.weight")
        h_attn_pre = None
        for l, (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
                four_norm, in_norm_w, qn, kn, post_attn_norm_w, pre_mlp_norm_w, post_mlp_norm_w) in enumerate(specs):
            residual = h
            if q_proj is not None and k_proj is not None and v_proj is not None:
                h_attn = h_attn_pre if h_attn_pre is not None else self._norm_w(h, in_norm_w, eps, norm_offset)
                h_attn_pre = None
                q = q_proj(h_attn)
                k = k_proj(h_attn)
                v = v_proj(h_attn)
                nh, nkv, hd = self._heads(q.shape[-1], k.shape[-1])
                q = q.view(batch_size, 1, nh, hd).transpose(1, 2)
                k = k.view(batch_size, 1, nkv, hd).transpose(1, 2)
                v = v.view(batch_size, 1, nkv, hd).transpose(1, 2)
                if qn is not None:
                    q = self._norm_w(q, qn, eps, norm_offset)
                if kn is not None:
                    k = self._norm_w(k, kn, eps, norm_offset)
                q = (q * cos_pos) + (_rotate_half(q) * sin_pos)
                k = (k * cos_pos) + (_rotate_half(k) * sin_pos)

                k_bufs[l].index_copy_(2, pos_t, k)
                v_bufs[l].index_copy_(2, pos_t, v)
                k_all = k_bufs[l]
                v_all = v_bufs[l]

                rep = nh // nkv
                scale = attn_scale_cfg or (1.0 / math.sqrt(hd))
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=attn_mask, scale=scale, enable_gqa=(rep > 1),
                )
                attn_out = attn_out.transpose(1, 2).reshape(batch_size, 1, nh * hd)
                attn_out = o_proj(attn_out) if o_proj is not None else attn_out
                if four_norm:
                    attn_out = self._norm_w(attn_out, post_attn_norm_w, eps, norm_offset)
                    h = residual + attn_out
                    h_mlp_pre = None
                elif gate_proj is not None and up_proj is not None:
                    h, h_mlp_pre = self._residual_norm_w(residual, attn_out, pre_mlp_norm_w, eps, norm_offset)
                else:
                    h = residual + attn_out
                    h_mlp_pre = None
            else:
                h = residual
                h_mlp_pre = None

            if gate_proj is not None and up_proj is not None:
                mlp_residual = h
                h_mlp = h_mlp_pre if h_mlp_pre is not None else self._norm_w(h, pre_mlp_norm_w, eps, norm_offset)
                gp = gate_proj(h_mlp)
                mlp_out = self._gated_mlp(gp, up_proj(h_mlp), use_gelu)
                mlp_out = down_proj(mlp_out) if down_proj is not None else mlp_out
                if four_norm:
                    mlp_out = self._norm_w(mlp_out, post_mlp_norm_w, eps, norm_offset)
                    h = mlp_residual + mlp_out
                    h_attn_pre = None
                elif l + 1 < num_specs and specs[l + 1][0] is not None:
                    h, h_attn_pre = self._residual_norm_w(mlp_residual, mlp_out, specs[l + 1][8], eps, norm_offset)
                else:
                    h, h_attn_pre = self._residual_norm_w(mlp_residual, mlp_out, final_norm_w, eps, norm_offset)
            else:
                h_attn_pre = None

        h = h_attn_pre if h_attn_pre is not None else self._norm_w(h, final_norm_w, eps, norm_offset)
        logits = self._lm_head_logits(h)
        return torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        use_cuda_graph: bool = True,
    ) -> torch.Tensor:
        if max_new_tokens <= 0:
            return input_ids.clone()
        curr_ids = input_ids.clone()
        logits, kv_cache = self.forward(curr_ids, kv_cache=None, last_only=True)
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        curr_ids = torch.cat([curr_ids, next_id], dim=-1)
        if max_new_tokens == 1:
            return curr_ids

        # Fast static KV-cache (and optional cached CUDA Graph) path when all layers have KV tensors
        num_layers = self.detected_num_layers
        if len(kv_cache) == num_layers and num_layers > 0:
            sample_k = kv_cache[0][0]
            batch_size, nkv, prompt_len, hd = sample_k.shape
            max_seq = prompt_len + max_new_tokens
            device = sample_k.device
            dtype = sample_k.dtype
            a = self._arch()

            if use_cuda_graph and device.type == "cuda" and max_new_tokens >= 4:
                cap = max(64, 1 << (max_seq - 1).bit_length())
                gkey = (batch_size, cap, str(device), dtype)
                entry = self._cuda_graph_cache.get(gkey)
                if entry is not None:
                    k_bufs = entry["k_bufs"]
                    v_bufs = entry["v_bufs"]
                    static_tok = entry["static_tok"]
                    pos_t = entry["pos_t"]
                    attn_mask = entry["attn_mask"]
                    static_out = entry["static_out"]
                    graph = entry["graph"]
                    for l in range(num_layers):
                        k_bufs[l][:, :, :prompt_len, :].copy_(kv_cache[l][0])
                        k_bufs[l][:, :, prompt_len:, :].zero_()
                        v_bufs[l][:, :, :prompt_len, :].copy_(kv_cache[l][1])
                        v_bufs[l][:, :, prompt_len:, :].zero_()
                    static_tok.copy_(next_id)
                    attn_mask.fill_(float("-inf"))
                    attn_mask[..., :prompt_len + 1].zero_()
                    for step in range(max_new_tokens - 1):
                        cur_pos = prompt_len + step
                        pos_t.fill_(cur_pos)
                        attn_mask[..., cur_pos] = 0.0
                        graph.replay()
                        curr_ids = torch.cat([curr_ids, static_out], dim=-1)
                        static_tok.copy_(static_out)
                    return curr_ids

                k_bufs = [torch.zeros((batch_size, nkv, cap, hd), device=device, dtype=dtype) for _ in range(num_layers)]
                v_bufs = [torch.zeros((batch_size, nkv, cap, hd), device=device, dtype=dtype) for _ in range(num_layers)]
                for l in range(num_layers):
                    k_bufs[l][:, :, :prompt_len, :].copy_(kv_cache[l][0])
                    v_bufs[l][:, :, :prompt_len, :].copy_(kv_cache[l][1])
                cos_table, sin_table = _get_rope_cos_sin(hd, a["rope_theta"], cap, device, dtype)
                static_tok = next_id.clone()
                pos_t = torch.tensor([prompt_len], device=device, dtype=torch.long)
                attn_mask = torch.full((1, 1, 1, cap), float("-inf"), device=device, dtype=torch.float32)
                attn_mask[..., :prompt_len + 1].zero_()

                try:
                    warm_out = self._forward_static_decode(static_tok, k_bufs, v_bufs, pos_t, cos_table, sin_table, attn_mask)
                    curr_ids = torch.cat([curr_ids, warm_out], dim=-1)
                    static_tok.copy_(warm_out)
                    pos_t.fill_(prompt_len + 1)
                    attn_mask[..., prompt_len + 1] = 0.0

                    g = torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(g):
                        static_out = self._forward_static_decode(static_tok, k_bufs, v_bufs, pos_t, cos_table, sin_table, attn_mask)
                    self._cuda_graph_cache[gkey] = {
                        "k_bufs": k_bufs,
                        "v_bufs": v_bufs,
                        "static_tok": static_tok,
                        "pos_t": pos_t,
                        "attn_mask": attn_mask,
                        "static_out": static_out,
                        "graph": g,
                    }
                    g.replay()
                    curr_ids = torch.cat([curr_ids, static_out], dim=-1)
                    static_tok.copy_(static_out)
                    for step in range(2, max_new_tokens - 1):
                        cur_pos = prompt_len + step
                        pos_t.fill_(cur_pos)
                        attn_mask[..., cur_pos] = 0.0
                        g.replay()
                        curr_ids = torch.cat([curr_ids, static_out], dim=-1)
                        static_tok.copy_(static_out)
                    return curr_ids
                except Exception:
                    # Fallback to eager static KV-cache below from step 1
                    for step in range(1, max_new_tokens - 1):
                        cur_pos = prompt_len + step
                        pos_t.fill_(cur_pos)
                        attn_mask[..., cur_pos] = 0.0
                        out_id = self._forward_static_decode(static_tok, k_bufs, v_bufs, pos_t, cos_table, sin_table, attn_mask)
                        curr_ids = torch.cat([curr_ids, out_id], dim=-1)
                        static_tok.copy_(out_id)
                    return curr_ids

            k_bufs = [torch.zeros((batch_size, nkv, max_seq, hd), device=device, dtype=dtype) for _ in range(num_layers)]
            v_bufs = [torch.zeros((batch_size, nkv, max_seq, hd), device=device, dtype=dtype) for _ in range(num_layers)]
            for l in range(num_layers):
                k_bufs[l][:, :, :prompt_len, :].copy_(kv_cache[l][0])
                v_bufs[l][:, :, :prompt_len, :].copy_(kv_cache[l][1])

            cos_table, sin_table = _get_rope_cos_sin(hd, a["rope_theta"], max_seq, device, dtype)
            static_tok = next_id.clone()
            pos_t = torch.tensor([prompt_len], device=device, dtype=torch.long)
            attn_mask = torch.full((1, 1, 1, max_seq), float("-inf"), device=device, dtype=torch.float32)
            attn_mask[..., :prompt_len + 1].zero_()

            for step in range(max_new_tokens - 1):
                cur_pos = prompt_len + step
                pos_t.fill_(cur_pos)
                attn_mask[..., cur_pos] = 0.0
                out_id = self._forward_static_decode(static_tok, k_bufs, v_bufs, pos_t, cos_table, sin_table, attn_mask)
                curr_ids = torch.cat([curr_ids, out_id], dim=-1)
                static_tok.copy_(out_id)
            return curr_ids

        for _ in range(max_new_tokens - 1):
            logits, kv_cache = self.forward(next_id, kv_cache=kv_cache)
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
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


def load_universal_subbit_model(shard_paths: List[str], packed_runtime: bool = False) -> UniversalSubBitModel:
    return UniversalSubBitModel(shard_paths, packed_runtime=packed_runtime)


class QuantizedPagedKVCache:
    """
    Point 35 (PagedKVCacheQuantization.lean): Per-token symmetric int8 quantized KV cache
    for long-context serving under 16 GB VRAM.
    """

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, max_seq_len: int, device: str = "cpu"):
        self.num_layers = num_layers
        self.k_q = [torch.zeros((1, num_kv_heads, max_seq_len, head_dim), dtype=torch.int8, device=device) for _ in range(num_layers)]
        self.v_q = [torch.zeros((1, num_kv_heads, max_seq_len, head_dim), dtype=torch.int8, device=device) for _ in range(num_layers)]
        self.k_s = [torch.ones((1, num_kv_heads, max_seq_len, 1), dtype=torch.float16, device=device) for _ in range(num_layers)]
        self.v_s = [torch.ones((1, num_kv_heads, max_seq_len, 1), dtype=torch.float16, device=device) for _ in range(num_layers)]

    def update(self, layer_idx: int, pos: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq = k.shape[2]
        ks = (k.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0).to(torch.float16)
        vs = (v.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0).to(torch.float16)
        self.k_q[layer_idx][:, :, pos: pos + seq] = torch.clamp(torch.round(k.float() / ks.float()), -127, 127).to(torch.int8)
        self.v_q[layer_idx][:, :, pos: pos + seq] = torch.clamp(torch.round(v.float() / vs.float()), -127, 127).to(torch.int8)
        self.k_s[layer_idx][:, :, pos: pos + seq] = ks
        self.v_s[layer_idx][:, :, pos: pos + seq] = vs
        k_out = (self.k_q[layer_idx][:, :, : pos + seq].float() * self.k_s[layer_idx][:, :, : pos + seq].float()).to(k.dtype)
        v_out = (self.v_q[layer_idx][:, :, : pos + seq].float() * self.v_s[layer_idx][:, :, : pos + seq].float()).to(v.dtype)
        return k_out, v_out
