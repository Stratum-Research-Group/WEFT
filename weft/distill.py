"""
weft/distill.py
===============
End-to-end Logit KL Distillation (QAT) for WEFT quantized models.
Precomputes frozen FP16/BF16 teacher output distributions so only one model
needs to reside in VRAM, then optimizes continuous scale parameters
(`scale_h`, `scale_l`, `scale_g`, `block_scale`) on the quantized student
using AdamW + cosine LR decay to maximize top-1 / top-5 / KL fidelity.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def precompute_teacher_probs(
    teacher_model: nn.Module,
    sample_ids: Sequence[torch.Tensor],
    device: torch.device | str | None = None,
    topk: int = 128,
) -> List[tuple[torch.Tensor, torch.Tensor]]:
    """
    Runs the frozen teacher once per sequence and returns CPU `(topk_indices, topk_probs)`
    at the last token. Using sparse top-k (`128` vs `262,144`) cuts memory by >2000x.
    """
    teacher_model.eval()
    dev = torch.device(device) if device is not None else next(
        (p.device for p in teacher_model.parameters()), torch.device("cpu")
    )
    out_list: List[tuple[torch.Tensor, torch.Tensor]] = []
    for ids in sample_ids:
        logits = teacher_model(input_ids=ids.to(dev)).logits[:, -1, :].float()
        k = min(topk, logits.size(-1))
        vals, idx = torch.topk(logits, k=k, dim=-1)
        probs = F.softmax(vals, dim=-1).cpu()
        out_list.append((idx.cpu(), probs))
    return out_list


def collect_scale_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Returns all continuous scale parameters in quantized WEFT layers."""
    scale_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if any(tag in name for tag in ("scale_h", "scale_l", "scale_g", "block_scale")):
            p.requires_grad_(True)
            scale_params.append(p)
        else:
            p.requires_grad_(False)
    return scale_params


def _sparse_or_dense_kl(logits: torch.Tensor, target: torch.Tensor | tuple[torch.Tensor, torch.Tensor], dev: torch.device) -> torch.Tensor:
    if isinstance(target, tuple):
        t_idx, t_prob = target
        s_vals = logits.gather(-1, t_idx.to(dev))
        return F.kl_div(F.log_softmax(s_vals, dim=-1), t_prob.to(dev), reduction="batchmean")
    return F.kl_div(F.log_softmax(logits, dim=-1), target.to(dev), reduction="batchmean")


def distill_weft_scales_kl(
    student_model: nn.Module,
    sample_ids: Sequence[torch.Tensor],
    teacher_probs: Sequence[torch.Tensor],
    steps: int = 40,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> Dict[str, float]:
    """
    Optimizes WEFT scale parameters end-to-end against precomputed teacher probabilities
    using KL divergence (`F.kl_div`), keeping bitboards/lattice points frozen.
    Returns `{"initial_kl": ..., "best_kl": ..., "num_scale_params": ...}`.
    """
    if not sample_ids or len(sample_ids) != len(teacher_probs):
        raise ValueError("sample_ids and teacher_probs must be non-empty and equal length")

    dev = next((p.device for p in student_model.parameters()), torch.device("cpu"))
    scale_params = collect_scale_parameters(student_model)
    if not scale_params:
        return {"initial_kl": 0.0, "best_kl": 0.0, "num_scale_params": 0}

    student_model.eval()
    with torch.no_grad():
        init_kl = 0.0
        for ids, t_prob in zip(sample_ids, teacher_probs):
            logits = student_model(input_ids=ids.to(dev)).logits[:, -1, :].float()
            init_kl += float(_sparse_or_dense_kl(logits, t_prob, dev).item())
        init_kl /= len(sample_ids)

    best_kl = init_kl
    best_state = [p.detach().clone() for p in scale_params]

    opt = torch.optim.AdamW(scale_params, lr=lr, eps=1e-4, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    used_gc = False
    if hasattr(student_model, "gradient_checkpointing_enable"):
        try:
            student_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            used_gc = True
        except Exception:
            pass

    try:
        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                total_loss = torch.zeros((), device=dev, dtype=torch.float32)
                for ids, t_prob in zip(sample_ids, teacher_probs):
                    logits = student_model(input_ids=ids.to(dev), use_cache=False).logits[:, -1, :].float()
                    loss = _sparse_or_dense_kl(logits, t_prob, dev)
                    (loss / len(sample_ids)).backward()
                    total_loss = total_loss + loss.detach() / len(sample_ids)
                torch.nn.utils.clip_grad_norm_(scale_params, max_norm=1.0)
                opt.step()
                sched.step()
                cur_kl = float(total_loss.item())
                if not torch.isfinite(total_loss):
                    break
                if cur_kl < best_kl:
                    best_kl = cur_kl
                    best_state = [p.detach().clone() for p in scale_params]
    finally:
        if used_gc and hasattr(student_model, "gradient_checkpointing_disable"):
            student_model.gradient_checkpointing_disable()

    with torch.no_grad():
        for p, bp in zip(scale_params, best_state):
            p.copy_(bp)
        for p in scale_params:
            p.requires_grad_(False)

    return {
        "initial_kl": init_kl,
        "best_kl": best_kl,
        "num_scale_params": len(scale_params),
    }


def distill_block_scales_mse(
    block_module: nn.Module,
    block_inputs: Sequence[torch.Tensor],
    teacher_outputs: Sequence[torch.Tensor],
    steps: int = 20,
    lr: float = 1e-3,
    extra_kwargs: Sequence[Dict] | None = None,
) -> Dict[str, float]:
    """
    Point 21: Block-wise (1-layer-at-a-time) distillation fitting 16 GB VRAM.
    Optimizes only the continuous scale parameters inside `block_module` against
    cached FP16 teacher block outputs using MSE loss.
    """
    if not block_inputs or len(block_inputs) != len(teacher_outputs):
        raise ValueError("block_inputs and teacher_outputs must be non-empty and equal length")

    dev = next((p.device for p in block_module.parameters()), torch.device("cpu"))
    scale_params = collect_scale_parameters(block_module)
    if not scale_params:
        return {"initial_mse": 0.0, "best_mse": 0.0, "num_scale_params": 0}

    block_module.eval()
    kw_list = list(extra_kwargs) if extra_kwargs is not None else [{} for _ in block_inputs]

    with torch.no_grad():
        init_mse = 0.0
        for x, y_ref, kw in zip(block_inputs, teacher_outputs, kw_list):
            out = block_module(x.to(dev), **kw)
            y_hat = out[0] if isinstance(out, tuple) else out
            init_mse += float(F.mse_loss(y_hat.float(), y_ref.to(dev).float()).item())
        init_mse /= len(block_inputs)

    best_mse = init_mse
    best_state = [p.detach().clone() for p in scale_params]
    opt = torch.optim.AdamW(scale_params, lr=lr)

    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            total_mse = 0.0
            for x, y_ref, kw in zip(block_inputs, teacher_outputs, kw_list):
                out = block_module(x.to(dev), **kw)
                y_hat = out[0] if isinstance(out, tuple) else out
                loss = F.mse_loss(y_hat.float(), y_ref.to(dev).float())
                (loss / len(block_inputs)).backward()
                total_mse += float(loss.detach().item()) / len(block_inputs)
            torch.nn.utils.clip_grad_norm_(scale_params, max_norm=1.0)
            opt.step()
            if total_mse < best_mse:
                best_mse = total_mse
                best_state = [p.detach().clone() for p in scale_params]

    with torch.no_grad():
        for p, bp in zip(scale_params, best_state):
            p.copy_(bp)
        for p in scale_params:
            p.requires_grad_(False)

    return {
        "initial_mse": init_mse,
        "best_mse": best_mse,
        "num_scale_params": len(scale_params),
    }


def ste_binarize(w: torch.Tensor) -> torch.Tensor:
    """
    Point 24: Straight-Through Estimator (STE) for {-1, +1} bitboards.
    Forward returns sign(w) (with 0 -> +1); backward passes gradient through clamped to [-1, 1].
    """
    w_clamped = w.clamp(-1.0, 1.0)
    b = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
    return w_clamped + (b - w_clamped).detach()


def distill_block_scales_cpu_offload(
    block_module: nn.Module,
    block_inputs: Sequence[torch.Tensor],
    teacher_outputs: Sequence[torch.Tensor],
    steps: int = 10,
    lr: float = 1e-3,
) -> Dict[str, float]:
    """
    Point 22: Streaming CPU-offloaded AdamW optimizer states (exp_avg / exp_avg_sq on 64 GB DDR5)
    while running forward/backward on `block_module`'s device.
    """
    dev = next((p.device for p in block_module.parameters()), torch.device("cpu"))
    scale_params = collect_scale_parameters(block_module)
    if not scale_params:
        return {"initial_mse": 0.0, "best_mse": 0.0, "num_scale_params": 0}

    cpu_params = [torch.nn.Parameter(p.detach().cpu().float().clone()) for p in scale_params]
    opt = torch.optim.AdamW(cpu_params, lr=lr)

    with torch.no_grad():
        init_mse = sum(
            float(F.mse_loss(block_module(x.to(dev)).float(), y.to(dev).float()).item())
            for x, y in zip(block_inputs, teacher_outputs)
        ) / len(block_inputs)

    best_mse = init_mse
    for _ in range(steps):
        opt.zero_grad()
        for p in scale_params:
            if p.grad is not None:
                p.grad.zero_()
        total_mse = 0.0
        with torch.enable_grad():
            for x, y in zip(block_inputs, teacher_outputs):
                loss = F.mse_loss(block_module(x.to(dev)).float(), y.to(dev).float())
                (loss / len(block_inputs)).backward()
                total_mse += float(loss.detach().item()) / len(block_inputs)
        for p_gpu, p_cpu in zip(scale_params, cpu_params):
            p_cpu.grad = p_gpu.grad.detach().cpu().float() if p_gpu.grad is not None else torch.zeros_like(p_cpu)
        opt.step()
        with torch.no_grad():
            for p_gpu, p_cpu in zip(scale_params, cpu_params):
                p_gpu.copy_(p_cpu.to(device=p_gpu.device, dtype=p_gpu.dtype))
        best_mse = min(best_mse, total_mse)

    for p in scale_params:
        p.requires_grad_(False)
    return {"initial_mse": init_mse, "best_mse": best_mse, "num_scale_params": len(scale_params)}


def select_proof_guided_cuts(
    layer_errors: Dict[str, float],
    max_cuts: int = 4,
) -> List[str]:
    """
    Point 25: Standalone proof-guided cut selection using WEFT's own per-layer
    Frobenius/spectral sensitivity bounds to pick the highest-error layers for
    block-wise distillation.
    """
    ranked = sorted(layer_errors.items(), key=lambda kv: kv[1], reverse=True)
    return [name for name, _ in ranked[:max(0, int(max_cuts))]]


def distill_blocks_proof_guided(
    blocks: Sequence[tuple],
    block_inputs: Sequence[Sequence[torch.Tensor]],
    teacher_outputs: Sequence[Sequence[torch.Tensor]],
    layer_errors: Dict[str, float],
    max_cuts: int = 4,
    steps: int = 10,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """
    Stage 3: Proof-guided block-wise distillation with CPU-offloaded AdamW.
    Selects the highest-error blocks via `select_proof_guided_cuts` and tunes
    one block at a time using `distill_block_scales_cpu_offload`.
    """
    selected_cuts = select_proof_guided_cuts(layer_errors, max_cuts=max_cuts) if layer_errors else []
    selected_set = set(selected_cuts)
    per_block: Dict[str, Dict[str, float]] = {}

    for (name, block_module), inputs, targets in zip(blocks, block_inputs, teacher_outputs):
        if selected_set and name not in selected_set:
            continue
        per_block[name] = distill_block_scales_cpu_offload(
            block_module=block_module,
            block_inputs=inputs,
            teacher_outputs=targets,
            steps=steps,
            lr=lr,
        )

    best_mses = [m["best_mse"] for m in per_block.values()]
    return {
        "selected_cuts": selected_cuts,
        "per_block": per_block,
        "total_blocks_distilled": len(per_block),
        "mean_best_mse": sum(best_mses) / len(best_mses) if best_mses else 0.0,
    }
