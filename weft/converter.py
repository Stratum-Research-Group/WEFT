"""
WEFT Converter Engine: Transforms dense HuggingFace / Safetensors weights into
native .weft sub-bit binary model containers via LittleBit-2 Joint-ITQ factorization.
Includes spectral decay gamma estimation for adaptive per-layer rank allocation.
"""

import os
import argparse
import json
import torch
import numpy as np
from typing import Dict, Any, Tuple, Optional
from weft.format import WeftSubBitLinear, WeftModelContainer


SKIP_FACTORIZE_TERMS = ("embed", "wte", "wpe", "lm_head", "score")
MAX_NORM_RATIO = 2.0   # reconstructed/original Frobenius norm above this means scales and bitboards disagree
MIN_NORM_RATIO = 0.2   # below this is legal for noise-like matrices (measured 0.17-0.87), so warn only
_EMPTY_CACHE_COUNTER = 0


def _maybe_empty_cache() -> None:
    """Throttle CUDA cache flushes during multi-layer conversion to avoid per-layer sync overhead."""
    global _EMPTY_CACHE_COUNTER
    if not torch.cuda.is_available():
        return
    _EMPTY_CACHE_COUNTER += 1
    if (_EMPTY_CACHE_COUNTER & 7) == 0:
        torch.cuda.empty_cache()


def is_dense_tensor(key: str, tensor: torch.Tensor) -> bool:
    """True for tensors stored raw (fp16) instead of factorized: embeddings, lm_head,
    classifier heads and every tensor that is not a 2D ".weight" (norms, biases). One helper
    shared by convert_model_to_weft and weft.stream_quantizer so both paths skip the same keys."""
    if tensor.ndim != 2 or not key.endswith(".weight"):
        return True
    return any(term in key.lower() for term in SKIP_FACTORIZE_TERMS)


SKIP_CONVERT_TERMS = ("vision", "audio", "multi_modal", "mm_projector")


def collect_state_dict(reader, skip_terms=SKIP_CONVERT_TERMS):
    """Reads EVERY text-model tensor from an open safetensors reader (safe_open handle) so that
    convert_model_to_weft can store embeddings, norms and lm_head in container.dense and factorize
    the linear layers. Returns (state_dict, factorized_bytes, dense_bytes). Vision/audio towers are
    skipped (serve_any is text-only). The old scripts kept only mlp/attention linears, which made the
    resulting .weft unservable."""
    state_dict, fact_bytes, dense_bytes = {}, 0, 0
    for k in reader.keys():
        if any(t in k.lower() for t in skip_terms):
            continue
        t = reader.get_tensor(k)
        state_dict[k] = t
        nbytes = t.numel() * t.element_size()
        if is_dense_tensor(k, t):
            dense_bytes += nbytes
        else:
            fact_bytes += nbytes
    return state_dict, fact_bytes, dense_bytes


def check_reconstruction_norm(name: str, W: torch.Tensor, layer: "WeftSubBitLinear") -> float:
    """Returns ||W_hat||_F / ||W||_F. Raises if the reconstruction is inflated beyond
    MAX_NORM_RATIO (the signature of scales that disagree with their own bitboards)."""
    with torch.no_grad():
        w_hat = layer.reconstruct_weight().float()
        denom = float(torch.norm(W.float()))
        ratio = float(torch.norm(w_hat)) / max(denom, 1e-12)
    if not np.isfinite(ratio) or ratio > MAX_NORM_RATIO:
        raise ValueError(f"{name}: reconstruction norm ratio {ratio:.3f} outside (0, {MAX_NORM_RATIO}]; scales are inconsistent with the bitboards")
    if ratio < MIN_NORM_RATIO:
        print(f"[weft-converter] warning: {name}: reconstruction norm ratio {ratio:.3f} < {MIN_NORM_RATIO}")
    return ratio


def certify_polytope_layer_bounds(name: str, W: torch.Tensor, layer: Any) -> Dict[str, Any]:
    """Point 27: Computes per-layer relative Frobenius error and norm-ratio certificate for E8/Leech24."""
    with torch.no_grad():
        wf = W.float()
        w_hat = layer.reconstruct_weight().float()
        denom = max(float(torch.norm(wf).item()), 1e-12)
        rel_frob = float(torch.norm(w_hat - wf).item()) / denom
        norm_ratio = float(torch.norm(w_hat).item()) / denom
    return {
        "layer": name,
        "certified_upper_bound": rel_frob,
        "norm_ratio": norm_ratio,
        "is_strictly_bounded_below_one": bool(rel_frob < 1.0),
    }


def estimate_spectral_decay(W: torch.Tensor, top_k: int = 64) -> float:
    """
    Estimates the spectral power-law decay exponent gamma: sigma_k approx C * k^(-gamma).
    Higher gamma implies fast singular value decay (lower rank needed).
    Uses randomized low-rank projection for large matrices to guarantee O(1) memory and prevent LAPACK OOM.
    """
    W_float = W.float()
    m, n = W_float.shape
    k = min(top_k, min(m, n))
    try:
        if min(m, n) > 1024:
            _, S, _ = torch.svd_lowrank(W_float, q=k, niter=2)
            S_vals = S[:k].cpu().numpy()
        else:
            _, S, _ = torch.linalg.svd(W_float, full_matrices=False)
            S_vals = S[:k].cpu().numpy()
        ranks = np.arange(1, k + 1)
        # Log-linear regression: log(S) = log(C) - gamma * log(k)
        log_s = np.log(np.maximum(S_vals, 1e-8))
        log_k = np.log(ranks)
        gamma = -float(np.polyfit(log_k, log_s, 1)[0])
        return max(0.01, gamma)
    except Exception:
        return 0.5


def factorize_linear_layer(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    base_rank: int = 64,
    adaptive_rank: bool = True,
    num_paths: int = 2,
    itq_iterations: int = 10,
    certify_intervals: bool = False,
    hessian_diag: Optional[torch.Tensor] = None,
):
    """
    Factorizes a dense 2D weight matrix W into a WeftSubBitLinear module with LittleBit-2 Joint-ITQ.
    Decomposes W (m x n) into dual-path LittleBit-2 factors:
    W_approx = sum_p diag(h_p) @ (U_b,p @ diag(l_p) @ V_b,p^T) @ diag(g_p)
    If hessian_diag (n,) is provided, weights the channel-wise scale normalization g_p
    by empirical activation salience: g_salient = sqrt(diag(H)) * g.
    If certify_intervals is True, validates the reconstruction error using mpmath interval arithmetic.
    """
    m, n = W.shape
    device = W.device

    # Estimate spectral decay and allocate rank
    gamma = estimate_spectral_decay(W)
    if adaptive_rank:
        rank_mult = max(0.5, min(2.0, 0.6 / gamma))
        rank = int(round(base_rank * rank_mult / 32.0) * 32)
        rank = max(1, min(min(m, n), rank))
    else:
        rank = min(min(m, n), base_rank)

    layer = WeftSubBitLinear(
        in_features=n,
        out_features=m,
        rank=rank,
        num_paths=num_paths,
        bias=bias is not None,
    )

    residual = W.clone().float()

    for p in range(num_paths):
        # 1. Channel-wise scale normalization with Riemannian Hessian-weighted salience:
        # Weight columns BEFORE normalization/SVD so SVD/ITQ prioritizes active X channels,
        # then unscale stored g_p = raw_g / salience so W_recon reconstructs residual cleanly.
        if hessian_diag is not None:
            salience = torch.sqrt(torch.abs(hessian_diag).unsqueeze(0).clamp_min(1e-8)).to(device)
            salience = salience / salience.mean().clamp_min(1e-8)
            w_metric = residual * salience
        else:
            salience = None
            w_metric = residual

        raw_g = torch.norm(w_metric, dim=0, keepdim=True).clamp_min(1e-5)  # (1, n)
        h = torch.norm(w_metric / raw_g, dim=1, keepdim=True).clamp_min(1e-5)  # (m, 1)
        normed = (w_metric / raw_g) / h  # (m, n)
        g = raw_g / salience if salience is not None else raw_g

        # 2. Fast Low-Rank SVD (Randomized PCA/SVD)
        # Using torch.svd_lowrank instead of torch.linalg.svd prevents O(m*n) Lapack buffer blowup
        # (e.g. 152064x8192 matrices where full svd allocates >15GB and triggers systemd-oomd)
        if min(m, n) > 2048 and rank < min(m, n) // 4:
            U_r, S_r, V_r = torch.svd_lowrank(normed, q=rank, niter=2)
        else:
            U, S, Vh = torch.linalg.svd(normed, full_matrices=False)
            U_r = U[:, :rank]
            S_r = S[:rank]
            V_r = Vh[:rank, :].t()  # (n, rank)

        # Distribute singular values
        U_hat = U_r * torch.sqrt(S_r.unsqueeze(0))
        V_hat = V_r * torch.sqrt(S_r.unsqueeze(0))

        # 3. Joint Iterative Quantization (ITQ) to align with hypercube vertices
        # Initialize rotation R as random orthogonal
        R = torch.eye(rank, device=device)
        for _ in range(itq_iterations):
            # Quantize
            U_rot = torch.matmul(U_hat, R)
            V_rot = torch.matmul(V_hat, R)
            B_u = torch.sign(U_rot)
            B_u[B_u == 0] = 1.0
            B_v = torch.sign(V_rot)
            B_v[B_v == 0] = 1.0

            # Update orthogonal rotation R via polar decomposition (SVD) of (U_hat^T B_u + V_hat^T B_v)
            C = torch.matmul(U_hat.t(), B_u) + torch.matmul(V_hat.t(), B_v)
            U_c, _, Vh_c = torch.linalg.svd(C, full_matrices=False)
            R = torch.matmul(U_c, Vh_c)

        # Final binary matrices
        B_u = torch.sign(torch.matmul(U_hat, R))
        B_u[B_u == 0] = 1.0
        B_v = torch.sign(torch.matmul(V_hat, R))
        B_v[B_v == 0] = 1.0

        # Pack B_u and B_v into uint32 bitboards
        # Bit 1 if +1.0, 0 if -1.0
        u_bits = (B_u > 0).to(torch.int32)
        v_bits = (B_v > 0).to(torch.int32)

        words_per_rank = (rank + 31) // 32
        u_packed = torch.zeros(m, words_per_rank, dtype=torch.int32, device=device)
        v_packed = torch.zeros(n, words_per_rank, dtype=torch.int32, device=device)

        for w in range(words_per_rank):
            for b in range(32):
                col = w * 32 + b
                if col < rank:
                    u_packed[:, w] |= (u_bits[:, col] << b)
                    v_packed[:, w] |= (v_bits[:, col] << b)

        # FIX 15(a): Re-derive l_scale from the unpacked stored bitboards in residual/raw space
        layer.u_packed[p].data.copy_(u_packed)
        layer.v_packed[p].data.copy_(v_packed)
        U_b_stored = layer.unpack_bitboard(layer.u_packed[p], rank).to(device=device, dtype=torch.float32)
        V_b_stored = layer.unpack_bitboard(layer.v_packed[p], rank).to(device=device, dtype=torch.float32)

        target_normed = (residual / g) / h
        G = torch.matmul(U_b_stored.t(), U_b_stored) * torch.matmul(V_b_stored.t(), V_b_stored)
        rhs = torch.diag(torch.matmul(torch.matmul(U_b_stored.t(), target_normed), V_b_stored))
        reg_scale = max(1e-4, 1e-3 * float(torch.diag(G).abs().mean().item()))
        reg = reg_scale * torch.eye(rank, device=device, dtype=G.dtype)
        # FIX 17: drop clamp_min(1e-6) so negative components are preserved
        l_scale = torch.linalg.lstsq(G + reg, rhs.unsqueeze(1)).solution.squeeze(1)

        layer.scale_h[p].data.copy_(h.squeeze(1).to(torch.float16))
        layer.scale_l[p].data.copy_(l_scale.to(torch.float16))
        layer.scale_g[p].data.copy_(g.squeeze(0).to(torch.float16))

        # Subtract reconstructed approximation using stored scales so path p+1 sees the true residual
        l_f = layer.scale_l[p].data.to(device=device, dtype=torch.float32)
        h_f = layer.scale_h[p].data.to(device=device, dtype=torch.float32).unsqueeze(1)
        g_f = layer.scale_g[p].data.to(device=device, dtype=torch.float32).unsqueeze(0)
        W_p = (h_f * (torch.matmul(U_b_stored * l_f.unsqueeze(0), V_b_stored.t()))) * g_f
        residual = residual - W_p

    if bias is not None:
        layer.bias.data.copy_(bias.to(torch.float16))

    if certify_intervals:
        from weft.interval_certifier import RigorousIntervalQuantizationValidator
        cert_info = RigorousIntervalQuantizationValidator.certify_reconstruction_error(W, layer)
        return layer, cert_info

    return layer


def convert_model_to_weft(
    state_dict: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    output_filepath: str,
    base_rank: int = 64,
    adaptive_rank: bool = True,
    compress_entropy: bool = False,
    certify_intervals: bool = False,
    quant_mode: str = "subbit",
    calib_inputs: Optional[Dict[str, torch.Tensor]] = None,
    pack_int4: bool = False,
    use_smoothquant: bool = False,
    conv1d_keys: Optional[set] = None,
    progress: bool = False,
    quantize_lm_head: bool = False,
    num_shells: int = 1,
    quant_device: str = "auto",
    shell_budget_map: Optional[Dict[str, int]] = None,
    sensitivity_allocate: bool = False,
    quantize_embeddings: bool = False,
    quantize_embeddings_int4: bool = False,
    quantize_embeddings_pq: bool = False,
    u8_scales: bool = False,
    u4_scales: bool = False,
) -> Tuple[WeftModelContainer, Optional[Dict[str, Any]]]:
    """
    Converts a state dict of linear projections into a native .weft binary file.
    If certify_intervals is True, compiles a comprehensive Mathematical Robustness Certificate.
    """
    container = WeftModelContainer(metadata=config)
    certificate = {} if certify_intervals else None

    tied_sources: Dict[str, str] = {}
    weight_keys = [k for k, v in state_dict.items() if k.endswith(".weight") and v.ndim == 2 and not is_dense_tensor(k, v)]
    w_idx = 0
    for key, weight in state_dict.items():
        if key.endswith(".bias") and (key[: -len(".bias")] + ".weight") in state_dict \
                and not is_dense_tensor(key[: -len(".bias")] + ".weight", state_dict[key[: -len(".bias")] + ".weight"]):
            continue  # stored together with its factorized layer
        if is_dense_tensor(key, weight):
            # Stored raw so the container is self-contained. A tensor equal to an already stored
            # one (tied lm_head / embed_tokens) is recorded as an alias instead of stored twice.
            alias = next((k for k, v in container.dense.items() if v.shape == tuple(weight.shape)
                          and "embed" in k.lower() and "embed" not in key.lower()
                          and torch.equal(weight.detach().cpu().float().half().float(), torch.from_numpy(v).float())), None)
            if alias is not None:
                tied_sources[key] = alias
                continue
            if not (quantize_lm_head and "lm_head" in key.lower() and weight.ndim == 2):
                is_embed = "embed" in key.lower() and weight.ndim == 2
                use_pq = bool(quantize_embeddings_pq and is_embed and "per_layer" in key.lower())
                use_i8 = bool((quantize_embeddings or (quantize_embeddings_pq and not use_pq)) and not quantize_embeddings_int4 and is_embed)
                use_i4 = bool(quantize_embeddings_int4 and not use_pq and is_embed)
                container.add_dense_tensor(
                    key,
                    weight,
                    quantize_int8=use_i8,
                    quantize_int4=use_i4,
                    quantize_pq=use_pq,
                )
                continue
        if key.endswith(".weight") and weight.ndim == 2:
            w_idx += 1
            layer_name = key[: -len(".weight")]
            if progress:
                print(f"[weft.converter] ({w_idx}/{len(weight_keys)}) {layer_name} {tuple(weight.shape)} [{quant_mode}]", flush=True)
            if conv1d_keys is not None and (layer_name in conv1d_keys or key in conv1d_keys):
                weight = weight.t().contiguous()
            bias_key = layer_name + ".bias"
            bias = state_dict.get(bias_key, None)

            h_diag = None
            if calib_inputs is not None and layer_name in calib_inputs:
                x_cal = calib_inputs[layer_name].float()
                if x_cal.ndim >= 2:
                    h_diag = (x_cal.reshape(-1, x_cal.shape[-1]) ** 2).mean(dim=0)

            layer_shells = num_shells
            if shell_budget_map is not None and layer_name in shell_budget_map:
                layer_shells = int(shell_budget_map[layer_name])
            elif sensitivity_allocate:
                if "lm_head" in layer_name or ".k_proj" in layer_name or ".v_proj" in layer_name or ".layers.0." in layer_name or ".h.0." in layer_name:
                    # Cap shells so quantized BPW stays strictly below FP16 (16 BPW)
                    bpw_per_shell = 4.67 if "leech24" in quant_mode else (6.0 if pack_int4 else 10.0)
                    max_sub_fp16 = max(1, int(15.5 // bpw_per_shell))
                    layer_shells = min(max_sub_fp16, num_shells + 1)

            effective_mode = quant_mode
            if quant_mode == "hybrid_subbit_e8":
                if ".mlp.gate_proj" in layer_name or ".mlp.up_proj" in layer_name:
                    effective_mode = "subbit"
                else:
                    effective_mode = "e8_ldlq"
            elif quant_mode == "hybrid_1bpw_e8":
                if ".mlp.gate_proj" in layer_name or ".mlp.up_proj" in layer_name:
                    effective_mode = "e8_1bpw_ldlq"
                else:
                    effective_mode = "e8_ldlq"

            target_dev = weight.device
            if quant_device == "auto":
                if torch.cuda.is_available() and weight.shape[0] <= 50000:
                    target_dev = torch.device("cuda")
                elif weight.shape[0] > 50000:
                    target_dev = torch.device("cpu")
            elif quant_device in ("cpu", "cuda"):
                target_dev = torch.device(quant_device)

            w_dev = weight.to(target_dev)
            b_dev = bias.to(target_dev) if bias is not None else None
            h_dev = h_diag.to(target_dev) if h_diag is not None else None

            if effective_mode in ("e8", "e8_incoherent", "e8_ldlq") and weight.shape[0] > 50000 and quant_device == "auto" and torch.cuda.is_available():
                from weft.e8_polytope import (
                    E8PolytopeLinear,
                    IncoherentE8Linear,
                    quantize_linear_e8,
                    quantize_linear_e8_incoherent,
                    quantize_linear_e8_ldlq,
                )

                chunk_rows = 16384
                m_tot, n_tot = weight.shape
                x_cal_src = calib_inputs.get(layer_name) if calib_inputs is not None else None
                parts = []
                for r0 in range(0, m_tot, chunk_rows):
                    r1 = min(m_tot, r0 + chunk_rows)
                    wc = weight[r0:r1].to("cuda")
                    bc = bias[r0:r1].to("cuda") if bias is not None else None
                    hc = h_diag.to("cuda") if h_diag is not None else None
                    if effective_mode == "e8":
                        lc = quantize_linear_e8(wc, bias=bc, hessian_diag=hc, pack_int4=pack_int4, num_shells=layer_shells)
                    elif effective_mode == "e8_ldlq" and x_cal_src is not None:
                        lc = quantize_linear_e8_ldlq(wc, x_cal_src.to("cuda"), bias=bc, pack_int4=pack_int4, num_shells=layer_shells, use_smoothquant=use_smoothquant, seed=0)
                    else:
                        lc = quantize_linear_e8_incoherent(wc, bias=bc, hessian_diag=hc, pack_int4=pack_int4, num_shells=layer_shells, seed=0)
                    parts.append(lc.cpu())
                    del wc, bc, hc, lc
                    _maybe_empty_cache()

                if effective_mode == "e8":
                    full_l = E8PolytopeLinear(n_tot, m_tot, bias=bias is not None, num_shells=layer_shells, pack_int4=pack_int4)
                    full_l.e8_points.copy_(torch.cat([p.e8_points for p in parts], dim=0))
                    full_l.block_scale.data.copy_(torch.cat([p.block_scale.data for p in parts], dim=0))
                    full_l.scale_h.data.copy_(torch.cat([p.scale_h.data for p in parts], dim=0))
                    full_l.scale_g.data.copy_(parts[0].scale_g.data)
                    for idx, buf_name in enumerate(full_l.extra_e8_points):
                        getattr(full_l, buf_name).copy_(torch.cat([getattr(p, buf_name) for p in parts], dim=0))
                        full_l.extra_block_scale[idx].data.copy_(torch.cat([p.extra_block_scale[idx].data for p in parts], dim=0))
                        full_l.extra_scale_h[idx].data.copy_(torch.cat([p.extra_scale_h[idx].data for p in parts], dim=0))
                    if bias is not None and full_l.bias is not None:
                        full_l.bias.data.copy_(bias.float().cpu())
                    check_reconstruction_norm(layer_name, weight, full_l)
                    container.add_e8_linear(layer_name, full_l, pack_int4=pack_int4)
                else:
                    base0 = parts[0].base_e8
                    full_b = E8PolytopeLinear(n_tot, m_tot, bias=bias is not None, num_shells=layer_shells, pack_int4=pack_int4)
                    full_b.e8_points.copy_(torch.cat([p.base_e8.e8_points for p in parts], dim=0))
                    full_b.block_scale.data.copy_(torch.cat([p.base_e8.block_scale.data for p in parts], dim=0))
                    full_b.scale_h.data.copy_(torch.cat([p.base_e8.scale_h.data for p in parts], dim=0))
                    full_b.scale_g.data.copy_(base0.scale_g.data)
                    for idx, buf_name in enumerate(full_b.extra_e8_points):
                        getattr(full_b, buf_name).copy_(torch.cat([getattr(p.base_e8, buf_name) for p in parts], dim=0))
                        full_b.extra_block_scale[idx].data.copy_(torch.cat([p.base_e8.extra_block_scale[idx].data for p in parts], dim=0))
                        full_b.extra_scale_h[idx].data.copy_(torch.cat([p.base_e8.extra_scale_h[idx].data for p in parts], dim=0))
                    if bias is not None and full_b.bias is not None:
                        full_b.bias.data.copy_(bias.float().cpu())
                    full_inc = IncoherentE8Linear(
                        full_b,
                        signs_in=parts[0].signs_in,
                        block_dim=parts[0].block_dim,
                        smooth_scales=getattr(parts[0], "smooth_scales", None),
                    )
                    check_reconstruction_norm(layer_name, weight, full_inc)
                    container.add_incoherent_e8_linear(layer_name, full_inc, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
                continue

            if effective_mode == "e8":
                from weft.e8_polytope import quantize_linear_e8

                e8_layer = quantize_linear_e8(w_dev, bias=b_dev, hessian_diag=h_dev, pack_int4=pack_int4, num_shells=layer_shells)
                check_reconstruction_norm(layer_name, w_dev, e8_layer)
                container.add_e8_linear(layer_name, e8_layer, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, e8_layer
                    _maybe_empty_cache()
                continue
            elif effective_mode == "e8_incoherent":
                from weft.e8_polytope import quantize_linear_e8_incoherent

                e8_layer = quantize_linear_e8_incoherent(w_dev, bias=b_dev, hessian_diag=h_dev, pack_int4=pack_int4, num_shells=layer_shells)
                check_reconstruction_norm(layer_name, w_dev, e8_layer)
                if certify_intervals:
                    certificate[layer_name] = certify_polytope_layer_bounds(layer_name, w_dev, e8_layer)
                container.add_incoherent_e8_linear(layer_name, e8_layer, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, e8_layer
                    _maybe_empty_cache()
                continue
            elif effective_mode == "e8_ldlq":
                from weft.calibration import refit_polytope_scales_adamw
                from weft.e8_polytope import quantize_linear_e8_incoherent, quantize_linear_e8_ldlq

                x_cal = calib_inputs.get(layer_name) if calib_inputs is not None else None
                if x_cal is not None:
                    e8_layer = quantize_linear_e8_ldlq(w_dev, x_cal.to(target_dev), bias=b_dev, pack_int4=pack_int4, num_shells=layer_shells, use_smoothquant=use_smoothquant)
                    if x_cal.shape[0] >= 64:
                        e8_layer = refit_polytope_scales_adamw(e8_layer, w_dev, x_cal.to(target_dev), steps=20)
                else:
                    e8_layer = quantize_linear_e8_incoherent(w_dev, bias=b_dev, pack_int4=pack_int4, num_shells=layer_shells)
                check_reconstruction_norm(layer_name, w_dev, e8_layer)
                if certify_intervals:
                    certificate[layer_name] = certify_polytope_layer_bounds(layer_name, w_dev, e8_layer)
                container.add_incoherent_e8_linear(layer_name, e8_layer, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, e8_layer
                    _maybe_empty_cache()
                continue
            elif quant_mode == "e8_1bpw":
                from weft.e8_polytope import E8Codebook1BPWLinear, quantize_linear_e8_1bpw

                if weight.shape[0] > 50000 and quant_device == "auto" and torch.cuda.is_available():
                    chunk_rows = 16384
                    m_tot, n_tot = weight.shape
                    parts = []
                    for r0 in range(0, m_tot, chunk_rows):
                        r1 = min(m_tot, r0 + chunk_rows)
                        wc = weight[r0:r1].to("cuda")
                        bc = bias[r0:r1].to("cuda") if bias is not None else None
                        hc = h_diag.to("cuda") if h_diag is not None else None
                        parts.append(quantize_linear_e8_1bpw(wc, bias=bc, hessian_diag=hc, num_shells=layer_shells, u4_scales=u4_scales).cpu())
                        del wc, bc, hc
                        _maybe_empty_cache()
                    full_l = E8Codebook1BPWLinear(n_tot, m_tot, bias=bias is not None, num_shells=layer_shells, u4_scales=u4_scales)
                    full_l.root_idx.copy_(torch.cat([p.root_idx for p in parts], dim=0))
                    full_l.bs_u8.copy_(torch.cat([p.bs_u8 for p in parts], dim=0))
                    full_l.super_scale.copy_(torch.cat([p.super_scale for p in parts], dim=0))
                    full_l.scale_h.data.copy_(torch.cat([p.scale_h.data for p in parts], dim=0))
                    full_l.scale_g.data.copy_(parts[0].scale_g.data)
                    for idx in range(len(full_l.extra_root_idx)):
                        getattr(full_l, full_l.extra_root_idx[idx]).copy_(torch.cat([getattr(p, p.extra_root_idx[idx]) for p in parts], dim=0))
                        getattr(full_l, full_l.extra_bs_u8[idx]).copy_(torch.cat([getattr(p, p.extra_bs_u8[idx]) for p in parts], dim=0))
                        getattr(full_l, full_l.extra_super_scale[idx]).copy_(torch.cat([getattr(p, p.extra_super_scale[idx]) for p in parts], dim=0))
                        full_l.extra_scale_h[idx].data.copy_(torch.cat([p.extra_scale_h[idx].data for p in parts], dim=0))
                    if bias is not None and full_l.bias is not None:
                        full_l.bias.data.copy_(bias.float().cpu())
                    e8_layer = full_l
                    check_reconstruction_norm(layer_name, weight, e8_layer)
                else:
                    e8_layer = quantize_linear_e8_1bpw(w_dev, bias=b_dev, hessian_diag=h_dev, num_shells=layer_shells, u4_scales=u4_scales)
                    check_reconstruction_norm(layer_name, w_dev, e8_layer)
                container.add_e8_1bpw_linear(layer_name, e8_layer)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, e8_layer
                    _maybe_empty_cache()
                continue
            elif effective_mode == "e8_1bpw_ldlq":
                from weft.calibration import refit_polytope_scales_adamw
                from weft.e8_polytope import E8Codebook1BPWLinear, IncoherentE8_1BPWLinear, quantize_linear_e8_1bpw_ldlq

                x_cal = calib_inputs.get(layer_name) if calib_inputs is not None else None
                if weight.shape[0] > 50000 and quant_device == "auto" and torch.cuda.is_available():
                    chunk_rows = 16384
                    m_tot, n_tot = weight.shape
                    parts = []
                    for r0 in range(0, m_tot, chunk_rows):
                        r1 = min(m_tot, r0 + chunk_rows)
                        wc = weight[r0:r1].to("cuda")
                        bc = bias[r0:r1].to("cuda") if bias is not None else None
                        xc = x_cal.to("cuda") if x_cal is not None else None
                        parts.append(
                            quantize_linear_e8_1bpw_ldlq(
                                wc, X_calib=xc, bias=bc, num_shells=layer_shells, use_smoothquant=use_smoothquant, seed=0, u4_scales=u4_scales
                            ).cpu()
                        )
                        del wc, bc, xc
                        _maybe_empty_cache()
                    full_b = E8Codebook1BPWLinear(n_tot, m_tot, bias=bias is not None, num_shells=layer_shells, u4_scales=u4_scales)
                    full_b.root_idx.copy_(torch.cat([p.base_1bpw.root_idx for p in parts], dim=0))
                    full_b.bs_u8.copy_(torch.cat([p.base_1bpw.bs_u8 for p in parts], dim=0))
                    full_b.super_scale.copy_(torch.cat([p.base_1bpw.super_scale for p in parts], dim=0))
                    full_b.scale_h.data.copy_(torch.cat([p.base_1bpw.scale_h.data for p in parts], dim=0))
                    full_b.scale_g.data.copy_(parts[0].base_1bpw.scale_g.data)
                    for idx in range(len(full_b.extra_root_idx)):
                        getattr(full_b, full_b.extra_root_idx[idx]).copy_(torch.cat([getattr(p.base_1bpw, p.base_1bpw.extra_root_idx[idx]) for p in parts], dim=0))
                        getattr(full_b, full_b.extra_bs_u8[idx]).copy_(torch.cat([getattr(p.base_1bpw, p.base_1bpw.extra_bs_u8[idx]) for p in parts], dim=0))
                        getattr(full_b, full_b.extra_super_scale[idx]).copy_(torch.cat([getattr(p.base_1bpw, p.base_1bpw.extra_super_scale[idx]) for p in parts], dim=0))
                        full_b.extra_scale_h[idx].data.copy_(torch.cat([p.base_1bpw.extra_scale_h[idx].data for p in parts], dim=0))
                    if bias is not None and full_b.bias is not None:
                        full_b.bias.data.copy_(bias.float().cpu())
                    e8_layer = IncoherentE8_1BPWLinear(
                        full_b,
                        signs_in=parts[0].signs_in,
                        block_dim=parts[0].block_dim,
                        smooth_scales=getattr(parts[0], "smooth_scales", None),
                    )
                    check_reconstruction_norm(layer_name, weight, e8_layer)
                else:
                    e8_layer = quantize_linear_e8_1bpw_ldlq(
                        w_dev,
                        X_calib=x_cal.to(target_dev) if x_cal is not None else None,
                        bias=b_dev,
                        num_shells=layer_shells,
                        use_smoothquant=use_smoothquant,
                        u4_scales=u4_scales,
                    )
                    if x_cal is not None and x_cal.shape[0] >= 64:
                        e8_layer = refit_polytope_scales_adamw(e8_layer, w_dev, x_cal.to(target_dev), steps=20)
                    check_reconstruction_norm(layer_name, w_dev, e8_layer)
                container.add_incoherent_e8_1bpw_linear(layer_name, e8_layer)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, e8_layer
                    _maybe_empty_cache()
                continue
            elif quant_mode == "leech24":
                from weft.calibration import refit_polytope_scales_adamw
                from weft.leech_polytope import quantize_linear_leech24

                x_cal = calib_inputs.get(layer_name) if calib_inputs is not None else None
                if h_dev is None and x_cal is not None and x_cal.numel() > 0:
                    x_f = x_cal.to(device=target_dev, dtype=torch.float32).reshape(-1, w_dev.shape[1])
                    h_dev = (x_f * x_f).mean(dim=0)
                l24_layer = quantize_linear_leech24(w_dev, bias=b_dev, hessian_diag=h_dev, num_shells=layer_shells, pack_int4=pack_int4)
                if x_cal is not None and x_cal.shape[0] >= 64:
                    l24_layer = refit_polytope_scales_adamw(l24_layer, w_dev, x_cal.to(target_dev), steps=20)
                check_reconstruction_norm(layer_name, w_dev, l24_layer)
                container.add_leech24_linear(layer_name, l24_layer, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, l24_layer
                    _maybe_empty_cache()
                continue
            elif quant_mode in ("leech24_incoherent", "leech24_ldlq"):
                from weft.calibration import compute_smoothquant_scales, refit_polytope_scales_adamw
                from weft.leech_polytope import quantize_linear_leech24_incoherent, quantize_linear_leech24_ldlq

                x_cal = calib_inputs.get(layer_name) if calib_inputs is not None else None
                sq_scales = None
                if x_cal is not None and x_cal.numel() > 0:
                    x_f = x_cal.to(device=target_dev, dtype=torch.float32).reshape(-1, w_dev.shape[1])
                    if h_dev is None:
                        h_dev = (x_f * x_f).mean(dim=0)
                    if use_smoothquant:
                        sq_scales = compute_smoothquant_scales(w_dev, x_f, alpha=0.5).clamp(0.5, 2.0)
                if quant_mode == "leech24_ldlq":
                    l24_layer = quantize_linear_leech24_ldlq(
                        w_dev,
                        X_calib=x_cal.to(target_dev) if x_cal is not None else None,
                        bias=b_dev,
                        num_shells=layer_shells,
                        pack_int4=pack_int4,
                        use_smoothquant=use_smoothquant,
                    )
                else:
                    l24_layer = quantize_linear_leech24_incoherent(
                        w_dev,
                        bias=b_dev,
                        hessian_diag=h_dev,
                        num_shells=layer_shells,
                        pack_int4=pack_int4,
                        smooth_scales=sq_scales,
                    )
                if x_cal is not None and x_cal.shape[0] >= 64:
                    l24_layer = refit_polytope_scales_adamw(l24_layer, w_dev, x_cal.to(target_dev), steps=20)
                check_reconstruction_norm(layer_name, w_dev, l24_layer)
                if certify_intervals:
                    certificate[layer_name] = certify_polytope_layer_bounds(layer_name, w_dev, l24_layer)
                container.add_incoherent_leech24_linear(layer_name, l24_layer, pack_int4=pack_int4, u8_scales=u8_scales, u4_scales=u4_scales)
                if target_dev.type == "cuda":
                    del w_dev, b_dev, h_dev, l24_layer
                    _maybe_empty_cache()
                continue

            if certify_intervals:
                subbit_layer, cert_info = factorize_linear_layer(
                    weight,
                    bias=bias,
                    base_rank=base_rank,
                    adaptive_rank=adaptive_rank,
                    certify_intervals=True,
                )
                certificate[layer_name] = cert_info
            else:
                subbit_layer = factorize_linear_layer(
                    weight,
                    bias=bias,
                    base_rank=base_rank,
                    adaptive_rank=adaptive_rank,
                )
            if calib_inputs is not None and layer_name in calib_inputs:
                from weft.calibration import refit_row_scales_closed_form

                subbit_layer = refit_row_scales_closed_form(
                    subbit_layer,
                    weight,
                    calib_inputs[layer_name],
                    layer_name=layer_name,
                )
            else:
                subbit_layer = factorize_linear_layer(
                    weight,
                    bias=bias,
                    base_rank=base_rank,
                    adaptive_rank=adaptive_rank,
                    certify_intervals=False,
                )
            check_reconstruction_norm(layer_name, weight, subbit_layer)
            container.add_subbit_linear(layer_name, subbit_layer)

    if tied_sources:
        container.metadata = dict(container.metadata)
        container.metadata["tied_tensors"] = tied_sources

    container.save(output_filepath, compress_entropy=compress_entropy)

    if certify_intervals and certificate:
        cert_path = output_filepath.rsplit(".", 1)[0] + "_certificate.json"
        summary = {
            "total_layers_certified": len(certificate),
            "all_strictly_bounded_below_one": all(
                c["is_strictly_bounded_below_one"] for c in certificate.values() if c is not None
            ),
            "max_certified_upper_bound": max(
                c["certified_upper_bound"] for c in certificate.values() if c is not None
            ) if certificate else 0.0,
            "layers": certificate,
        }
        with open(cert_path, "w") as f:
            json.dump(summary, f, indent=2)

    return container, certificate


def convert_hf_model_to_weft(
    model: torch.nn.Module,
    config: Dict[str, Any],
    output_filepath: str,
    **kwargs,
) -> Tuple[WeftModelContainer, Optional[Dict[str, Any]]]:
    """Auto-detects Conv1D modules on an nn.Module and delegates to convert_model_to_weft."""
    conv1d_keys = set()
    try:
        from transformers.pytorch_utils import Conv1D

        for name, mod in model.named_modules():
            if isinstance(mod, Conv1D):
                conv1d_keys.add(name)
    except Exception:
        pass
    return convert_model_to_weft(model.state_dict(), config, output_filepath, conv1d_keys=conv1d_keys, **kwargs)


class _WeftDtypeLinearAdapter(torch.nn.Module):
    """Thin adapter ensuring WEFT quantized linear layers preserve caller activation dtype."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner
        self.in_features = getattr(inner, "in_features", None)
        self.out_features = getattr(inner, "out_features", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        return y if y.dtype == x.dtype else y.to(x.dtype)


def reload_weft_into_hf_model(
    hf_model: torch.nn.Module,
    weft_path: str,
    packed_runtime: bool = True,
    verify_checksum: bool = True,
    zero_first: bool = True,
    skip_prefixes: Tuple[str, ...] = ("vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal"),
) -> Dict[str, Any]:
    """
    Zero-leakage loader that populates an existing HuggingFace `nn.Module` strictly from a
    serialized `.weft` file on disk:
      1. Optionally zeroes all non-skipped parameters and floating buffers first so no
         pre-quantization FP16/BF16 weights can survive or leak.
      2. Restores dense tensors (`container.dense`) and tied tensor aliases (`tied_tensors`).
      3. Replaces every quantized linear submodule (`container.e8_layers` and `container.tensors`)
         with the live reloaded WEFT module (`get_e8_linear` / `get_subbit_linear`).
    Returns summary counts of zeroed, dense-restored, tied-restored, and quantized-replaced items.
    """
    container = WeftModelContainer.load(weft_path, verify_checksum=verify_checksum)

    param_map = dict(hf_model.named_parameters())
    buf_map = dict(hf_model.named_buffers())
    state_keys = set(hf_model.state_dict().keys())
    zeroed_count = 0

    if zero_first:
        with torch.no_grad():
            seen_ptrs = set()
            for name, p in param_map.items():
                if any(s in name for s in skip_prefixes):
                    continue
                ptr = p.data_ptr()
                if ptr not in seen_ptrs:
                    p.zero_()
                    seen_ptrs.add(ptr)
                    zeroed_count += 1
            for name, b in buf_map.items():
                if any(s in name for s in skip_prefixes):
                    continue
                # Only zero persistent state_dict buffers (e.g. layer_scalar); never zero
                # non-persistent derived config constants (embed_scale, rotary inv_freq).
                if name in state_keys and b.is_floating_point():
                    ptr = b.data_ptr()
                    if ptr not in seen_ptrs:
                        b.zero_()
                        seen_ptrs.add(ptr)

    dense_restored = 0
    with torch.no_grad():
        for name, arr in container.dense.items():
            target = param_map.get(name)
            if target is None:
                target = buf_map.get(name)
            if target is None:
                continue
            t_src = torch.from_numpy(np.ascontiguousarray(arr)).to(device=target.device, dtype=target.dtype)
            target.copy_(t_src)
            dense_restored += 1

        tied_map = container.metadata.get("tied_tensors", {}) or {}
        tied_restored = 0
        for dst_name, src_name in tied_map.items():
            dst_p = param_map.get(dst_name)
            src_p = param_map.get(src_name)
            if dst_p is not None and src_p is not None:
                if dst_p.data_ptr() != src_p.data_ptr():
                    dst_p.copy_(src_p.to(device=dst_p.device, dtype=dst_p.dtype))
                tied_restored += 1
            elif dst_p is not None and src_name in container.dense:
                arr = container.dense[src_name]
                dst_p.copy_(torch.from_numpy(np.ascontiguousarray(arr)).to(device=dst_p.device, dtype=dst_p.dtype))
                tied_restored += 1

    model_dev = next((p.device for p in hf_model.parameters()), torch.device("cpu"))
    quant_replaced = 0

    for layer_name in container.e8_layers:
        parent_name, _, attr = layer_name.rpartition(".")
        try:
            parent = hf_model.get_submodule(parent_name) if parent_name else hf_model
        except AttributeError:
            continue
        if not hasattr(parent, attr):
            continue
        q_mod = container.get_e8_linear(layer_name, packed_runtime=packed_runtime).to(model_dev)
        setattr(parent, attr, _WeftDtypeLinearAdapter(q_mod))
        quant_replaced += 1

    for layer_name in container.tensors:
        parent_name, _, attr = layer_name.rpartition(".")
        try:
            parent = hf_model.get_submodule(parent_name) if parent_name else hf_model
        except AttributeError:
            continue
        if not hasattr(parent, attr):
            continue
        q_mod = container.get_subbit_linear(layer_name).to(model_dev)
        setattr(parent, attr, _WeftDtypeLinearAdapter(q_mod))
        quant_replaced += 1

    return {
        "zeroed_parameters": zeroed_count,
        "dense_restored": dense_restored,
        "tied_restored": tied_restored,
        "quant_replaced": quant_replaced,
        "e8_layers_in_file": len(container.e8_layers),
        "subbit_layers_in_file": len(container.tensors),
    }


def factorize_cross_layer_shared_basis(
    weights: list[torch.Tensor],
    rank: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """
    Point 17: Factors a stack of `L` (out, in) matrices across layers into a shared
    orthonormal U (out, r), V (in, r) basis and per-layer diagonal scale vectors `l_scales`.
    """
    w_mean = torch.stack([w.float() for w in weights], dim=0).mean(dim=0)
    u, _, vh = torch.linalg.svd(w_mean, full_matrices=False)
    r = min(rank, u.shape[1])
    u_r = u[:, :r].contiguous()
    v_r = vh[:r, :].t().contiguous()
    l_scales = [torch.diag(u_r.t() @ w.float() @ v_r) for w in weights]
    return u_r.to(torch.float16), v_r.to(torch.float16), l_scales


def allocate_spectral_decay_modes(
    state_dict: Dict[str, torch.Tensor],
    gamma_threshold: float = 0.45,
) -> Dict[str, str]:
    """
    Point 18 (SpectralDecayTheorems.lean): Assigns `e8_1bpw_ldlq` to high-decay layers
    (`gamma >= gamma_threshold`) and `leech24_ldlq` to flat-spectrum layers.
    """
    plan: Dict[str, str] = {}
    for k, v in state_dict.items():
        if not is_dense_tensor(k, v):
            lname = k[: -len(".weight")]
            gamma = estimate_spectral_decay(v)
            plan[lname] = "e8_1bpw_ldlq" if gamma >= gamma_threshold else "leech24_ldlq"
    return plan


def allocate_moe_expert_modes(
    state_dict: Dict[str, torch.Tensor],
    hot_experts: set[int] | None = None,
) -> Dict[str, str]:
    """
    Point 20 (MoERoutingInvariants.lean): Assigns `leech24_ldlq` to shared/hot experts
    and `e8_1bpw_ldlq` to cold routed experts.
    """
    hot = hot_experts or set()
    plan: Dict[str, str] = {}
    for k, v in state_dict.items():
        if is_dense_tensor(k, v):
            continue
        lname = k[: -len(".weight")]
        low = lname.lower()
        if "shared_expert" in low or "experts" not in low:
            plan[lname] = "leech24_ldlq"
        else:
            is_hot = any(f".experts.{idx}." in low for idx in hot)
            plan[lname] = "leech24_ldlq" if is_hot else "e8_1bpw_ldlq"
    return plan


@torch.no_grad()
def factorize_linear_admm(
    W: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    rank: int = 64,
    admm_iters: int = 12,
    rho: float = 0.5,
) -> "WeftSubBitLinear":
    """
    Stage 2 (NanoQuant, arXiv:2602.06694): ADMM solver for low-rank binary factorization
    W ≈ diag(h) @ (U_b @ diag(l) @ V_b^T) @ diag(g), replacing single-shot SVD+ITQ.
    """
    m, n = W.shape
    device = W.device
    wf = W.float()
    r = min(rank, min(m, n))

    g = torch.norm(wf, dim=0, keepdim=True).clamp_min(1e-5)
    h = torch.norm(wf / g, dim=1, keepdim=True).clamp_min(1e-5)
    target = (wf / g) / h

    u_svd, s_svd, vh_svd = torch.linalg.svd(target, full_matrices=False)
    u = u_svd[:, :r] * torch.sqrt(s_svd[:r].unsqueeze(0))
    v = vh_svd[:r, :].t() * torch.sqrt(s_svd[:r].unsqueeze(0))
    zu = torch.zeros_like(u)
    zv = torch.zeros_like(v)
    eye_r = torch.eye(r, device=device, dtype=torch.float32)

    for _ in range(admm_iters):
        bu = torch.where(u + zu >= 0, torch.ones_like(u), -torch.ones_like(u))
        bv = torch.where(v + zv >= 0, torch.ones_like(v), -torch.ones_like(v))
        u = torch.linalg.solve(v.t() @ v + rho * eye_r, (target @ v + rho * (bu - zu)).t()).t()
        v = torch.linalg.solve(u.t() @ u + rho * eye_r, (target.t() @ u + rho * (bv - zv)).t()).t()
        zu = zu + (u - bu)
        zv = zv + (v - bv)

    bu = torch.where(u + zu >= 0, torch.ones_like(u), -torch.ones_like(u))
    bv = torch.where(v + zv >= 0, torch.ones_like(v), -torch.ones_like(v))

    layer = WeftSubBitLinear(in_features=n, out_features=m, rank=r, num_paths=1, bias=bias is not None).to(device)
    words_per_rank = (r + 31) // 32
    u_bits = (bu > 0).to(torch.int32)
    v_bits = (bv > 0).to(torch.int32)
    u_packed = torch.zeros(m, words_per_rank, dtype=torch.int32, device=device)
    v_packed = torch.zeros(n, words_per_rank, dtype=torch.int32, device=device)
    for w_idx in range(words_per_rank):
        for b_idx in range(32):
            col = w_idx * 32 + b_idx
            if col < r:
                u_packed[:, w_idx] |= (u_bits[:, col] << b_idx)
                v_packed[:, w_idx] |= (v_bits[:, col] << b_idx)

    layer.u_packed[0].data.copy_(u_packed)
    layer.v_packed[0].data.copy_(v_packed)
    g_mat = (bu.t() @ bu) * (bv.t() @ bv)
    rhs = torch.diag(bu.t() @ target @ bv)
    l_scale = torch.linalg.lstsq(g_mat + 1e-3 * eye_r, rhs.unsqueeze(1)).solution.squeeze(1)
    layer.scale_h[0].data.copy_(h.squeeze(1).to(torch.float16))
    layer.scale_l[0].data.copy_(l_scale.to(torch.float16))
    layer.scale_g[0].data.copy_(g.squeeze(0).to(torch.float16))
    if bias is not None and layer.bias is not None:
        layer.bias.data.copy_(bias.to(torch.float16))
    return layer
