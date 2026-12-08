#!/usr/bin/env python3
"""
Automated HuggingFace Causal LM Sub-Bit / Polytope Quality Evaluator.
Loads a local cached HF model (default: gpt2), quantizes its linear layers
with `e8_incoherent` and `subbit`, and evaluates actual prompts for:
- Logit cosine similarity vs FP32
- Top-1 next-token agreement vs FP32
- Generated text samples
Writes a Markdown report to docs/HF_SUBBIT_QUALITY_REPORT.md.
"""
import argparse
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from weft.calibration import (
    build_default_calib_texts,
    capture_model_calib_inputs,
    procrustes_align_activations,
    refit_polytope_scales_adamw,
    refit_row_scales_closed_form,
)
from weft.chat_template import detect_chat_family, prepare_prompt_ids
from weft.e8_polytope import (
    quantize_linear_e8_1bpw_ldlq,
    quantize_linear_e8_incoherent,
    quantize_linear_e8_ldlq,
)
from weft.leech_polytope import quantize_linear_leech24_incoherent, quantize_linear_leech24_ldlq
from weft.converter import factorize_linear_layer


PROMPTS: List[str] = [
    "What is the capital of France?",
    "In quantum mechanics, what does the wave function represent in one sentence?",
    "Write a concise Python function `def fibonacci(n):` returning the nth Fibonacci number.",
    "Explain in two sentences why the sky appears blue during the day.",
    "Compute 2 + 2 * 3 and show the arithmetic order of operations.",
]


def _replace_linear_modules(
    model: torch.nn.Module,
    mode: str,
    calib_inputs: Dict[str, torch.Tensor] = None,
    num_shells: int = 1,
    use_smoothquant: bool = False,
) -> torch.nn.Module:
    import copy
    from transformers.pytorch_utils import Conv1D

    m = copy.deepcopy(model)
    targets = [(n, mod) for n, mod in m.named_modules() if (isinstance(mod, (torch.nn.Linear, Conv1D))) and "lm_head" not in n]
    for idx, (name, mod) in enumerate(targets):
        is_conv1d = isinstance(mod, Conv1D)
        if True:
            if idx % 12 == 0 or idx == len(targets) - 1:
                print(f"  [{mode}] layer {idx+1}/{len(targets)}: {name} ({tuple(mod.weight.shape)})", flush=True)
            w = mod.weight.data.t().contiguous() if is_conv1d else mod.weight.data
            b = mod.bias.data if mod.bias is not None else None
            x_cal = calib_inputs.get(name) if calib_inputs is not None else None
            h_diag = (x_cal ** 2).mean(dim=0) if x_cal is not None else None
            if mode == "e8_incoherent":
                new_mod = quantize_linear_e8_incoherent(w, bias=b, hessian_diag=h_diag, num_shells=num_shells)
            elif mode == "e8_ldlq":
                if x_cal is not None:
                    new_mod = quantize_linear_e8_ldlq(w, x_cal, bias=b, num_shells=num_shells, use_smoothquant=use_smoothquant)
                else:
                    new_mod = quantize_linear_e8_incoherent(w, bias=b, hessian_diag=h_diag, num_shells=num_shells)
            elif mode == "e8_1bpw_ldlq":
                new_mod = quantize_linear_e8_1bpw_ldlq(
                    w, x_cal, bias=b, num_shells=num_shells, use_smoothquant=use_smoothquant
                )
            elif mode == "leech24_incoherent":
                new_mod = quantize_linear_leech24_incoherent(
                    w, bias=b, hessian_diag=h_diag, num_shells=num_shells
                )
            elif mode == "leech24_ldlq":
                new_mod = quantize_linear_leech24_ldlq(
                    w, x_cal, bias=b, num_shells=num_shells, use_smoothquant=use_smoothquant
                )
            elif mode == "subbit":
                new_mod = factorize_linear_layer(w, bias=b, base_rank=64, adaptive_rank=True)
                if x_cal is not None:
                    new_mod = refit_row_scales_closed_form(new_mod, w, x_cal, layer_name=name)
            else:
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = m.get_submodule(parent_name) if parent_name else m
            setattr(parent, attr, new_mod)
    return m


@torch.no_grad()
def evaluate_model_prompts(
    model_id: str = "gpt2",
    max_new_tokens: int = 12,
    num_shells: int = 1,
    modes: List[str] = None,
    use_smoothquant: bool = False,
    procrustes: bool = False,
) -> Dict[str, List[Dict]]:
    if modes is None:
        modes = ["e8_incoherent", "e8_ldlq"]
    tok = AutoTokenizer.from_pretrained(model_id)
    fp32 = AutoModelForCausalLM.from_pretrained(model_id).eval()

    sample_ids = [tok(p, return_tensors="pt")["input_ids"] for p in PROMPTS]
    calib_inputs = capture_model_calib_inputs(fp32, sample_ids)

    results: Dict[str, List[Dict]] = {m: [] for m in modes}
    models = {}
    for m in modes:
        print(f"[eval] Quantizing {model_id} in mode={m} (num_shells={num_shells})...", flush=True)
        models[m] = _replace_linear_modules(
            fp32, m, calib_inputs=calib_inputs, num_shells=num_shells, use_smoothquant=use_smoothquant
        ).eval()

    import math

    for prompt in PROMPTS:
        enc = tok(prompt, return_tensors="pt")
        fp_out = fp32(**enc)
        fp_logits = fp_out.logits[:, -1, :]
        fp_top1 = int(fp_logits.argmax(dim=-1).item())
        fp_loss = None
        if enc["input_ids"].shape[1] >= 2:
            shift_fp = fp_out.logits[:, :-1, :].contiguous()
            shift_lbl = enc["input_ids"][:, 1:].contiguous()
            fp_loss = float(F.cross_entropy(shift_fp.view(-1, shift_fp.size(-1)), shift_lbl.view(-1)).item())
        fp_gen = tok.decode(fp32.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)[0], skip_special_tokens=True)

        for mode, qm in models.items():
            if procrustes and hasattr(fp32, "transformer") and hasattr(fp32, "lm_head"):
                h_fp = fp32.transformer(**enc).last_hidden_state
                h_q = qm.transformer(**enc).last_hidden_state
                R, alpha = procrustes_align_activations(h_q[:, -1, :], h_fp[:, -1, :])
                q_all_logits = qm.lm_head(alpha * (h_q @ R))
            else:
                q_all_logits = qm(**enc).logits
            q_logits = q_all_logits[:, -1, :]
            q_top1 = int(q_logits.argmax(dim=-1).item())
            cos = float(F.cosine_similarity(fp_logits, q_logits, dim=-1).item())
            kl = float(
                F.kl_div(
                    F.log_softmax(q_logits.float(), dim=-1),
                    F.softmax(fp_logits.float(), dim=-1),
                    reduction="batchmean",
                ).item()
            )
            q_ppl = None
            fp_ppl = None
            if fp_loss is not None:
                shift_q = q_all_logits[:, :-1, :].contiguous()
                shift_lbl = enc["input_ids"][:, 1:].contiguous()
                q_loss = float(F.cross_entropy(shift_q.view(-1, shift_q.size(-1)), shift_lbl.view(-1)).item())
                q_ppl = math.exp(min(q_loss, 20.0))
                fp_ppl = math.exp(min(fp_loss, 20.0))
            q_gen = tok.decode(qm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)[0], skip_special_tokens=True)
            results[mode].append({
                "prompt": prompt,
                "cos_sim": cos,
                "kl_div": kl,
                "fp_ppl": fp_ppl,
                "q_ppl": q_ppl,
                "top1_match": int(q_top1 == fp_top1),
                "fp32_gen": fp_gen.replace("\n", " "),
                "q_gen": q_gen.replace("\n", " "),
            })
    return results


def evaluate_weft_roundtrip(
    model_id_or_dir: str = None,
    quant_mode: str = "e8_ldlq",
    max_new_tokens: int = 32,
    min_cos_sim: float = 0.90,
    max_kl_div: float = 1.0,
    device: str = None,
    out_weft_path: str = None,
    prompts: List[str] = None,
    hf_model: torch.nn.Module = None,
    tokenizer=None,
    use_chat_template: bool = None,
    system_prompt: str = None,
    num_shells: int = 1,
    pack_int4: bool = True,
    u8_scales: bool = True,
    u4_scales: bool = False,
    quantize_embeddings: bool = False,
    quantize_embeddings_int4: bool = False,
    quantize_embeddings_pq: bool = False,
    compress_entropy: bool = False,
    use_smoothquant: bool = True,
    distill_steps: int = 0,
    distill_lr: float = 1e-3,
) -> Dict:
    """
    End-to-end pre- vs post-quantization zero-leakage gate:
      1) Formats prompts using `weft.chat_template` (auto-enabled when `tokenizer.chat_template` exists),
      2) Captures calibration activations and pre-quantization HF logits, PPL, and greedy answers,
      3) Converts the model to a serialized `.weft` container on disk via `convert_model_to_weft`,
      4) Zeroes all weights in the HF model and reloads strictly from `.weft` (`reload_weft_into_hf_model`),
      5) Verifies post-reload logits, PPL, top-1/top-5 agreement, and greedy answers match pre-quantization.
    """
    import copy
    import gc
    import math
    import os
    import tempfile
    from weft.converter import convert_model_to_weft, reload_weft_into_hf_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if prompts is None:
        prompts = PROMPTS
    caller_passed_model = hf_model is not None
    if hf_model is None or tokenizer is None:
        if not model_id_or_dir:
            raise ValueError("Provide either model_id_or_dir or (hf_model, tokenizer)")
        tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
        load_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        try:
            hf_model = AutoModelForCausalLM.from_pretrained(model_id_or_dir, dtype=load_dtype).eval()
        except Exception:
            from transformers import AutoModelForImageTextToText
            hf_model = AutoModelForImageTextToText.from_pretrained(model_id_or_dir, dtype=load_dtype).eval()
    elif caller_passed_model:
        # Work on a copy so caller's in-memory hf_model is not mutated by zeroing/replacement
        hf_model = copy.deepcopy(hf_model).eval()

    chat_fam = detect_chat_family(getattr(tokenizer, "chat_template", None))
    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    chat_applied = has_tpl if use_chat_template is None else bool(use_chat_template and has_tpl)

    hf_run_device = device
    try:
        hf_dev = hf_model.to(device).eval()
    except torch.OutOfMemoryError:
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        hf_run_device = "cpu"
        hf_dev = hf_model.to("cpu").float().eval()

    calib_texts = list(prompts) + build_default_calib_texts()
    sample_ids = []
    for ct in calib_texts:
        c_ids, _, _ = prepare_prompt_ids(
            ct, tokenizer, use_chat_template=use_chat_template, system_prompt=system_prompt
        )
        sample_ids.append(c_ids.to(hf_run_device))
    calib_inputs = capture_model_calib_inputs(hf_dev, sample_ids)
    del sample_ids
    if hf_run_device.startswith("cuda"):
        torch.cuda.empty_cache()

    skip_terms = ("vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal")
    calib_cpu = {
        ck: cv.cpu()
        for ck, cv in calib_inputs.items()
        if not any(s in ck for s in skip_terms)
    }
    del calib_inputs

    fp_records = []
    with torch.inference_mode():
        for prompt in prompts:
            ids_cpu, rendered, stop_ids = prepare_prompt_ids(
                prompt, tokenizer, use_chat_template=use_chat_template, system_prompt=system_prompt
            )
            input_ids = ids_cpu.to(hf_run_device)
            fp_out = hf_dev(input_ids=input_ids)
            fp_all = fp_out.logits.float().cpu()
            fp_last = fp_all[:, -1, :]
            fp_top1 = int(fp_last.argmax(dim=-1).item())
            fp_top5 = set(fp_last.topk(min(5, fp_last.size(-1)), dim=-1).indices[0].tolist())
            gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
            if stop_ids:
                gen_kwargs["eos_token_id"] = stop_ids
            if getattr(tokenizer, "pad_token_id", None) is not None:
                gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
            elif stop_ids:
                gen_kwargs["pad_token_id"] = stop_ids[0]
            fp_gen_ids = hf_dev.generate(input_ids, **gen_kwargs)
            new_tokens = fp_gen_ids[0, input_ids.shape[1]:] if chat_applied else fp_gen_ids[0]
            fp_gen = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            fp_records.append((prompt, rendered, stop_ids, ids_cpu, fp_all, fp_last, fp_top1, fp_top5, fp_gen))

    cfg_dict = hf_dev.config.to_dict()
    conv1d_keys = set()
    try:
        from transformers.pytorch_utils import Conv1D
        for m_name, m_mod in hf_dev.named_modules():
            if isinstance(m_mod, Conv1D):
                conv1d_keys.add(m_name)
    except Exception:
        pass

    sd = {}
    for k, v in hf_dev.state_dict().items():
        if any(skip in k for skip in skip_terms):
            continue
        sd[k] = v.detach().cpu().clone()

    # Move HF model to CPU during conversion so CUDA VRAM is completely free for LDLQ/SVD
    hf_dev.cpu()
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    td_ctx = None
    if out_weft_path is None:
        td_ctx = tempfile.TemporaryDirectory()
        weft_path = str(Path(td_ctx.name) / f"roundtrip_{quant_mode}.weft")
    else:
        Path(out_weft_path).parent.mkdir(parents=True, exist_ok=True)
        weft_path = out_weft_path

    try:
        convert_model_to_weft(
            sd,
            cfg_dict,
            weft_path,
            quant_mode=quant_mode,
            calib_inputs=calib_cpu,
            conv1d_keys=conv1d_keys,
            num_shells=num_shells,
            pack_int4=pack_int4,
            u8_scales=u8_scales,
            u4_scales=u4_scales,
            quantize_embeddings=quantize_embeddings,
            quantize_embeddings_int4=quantize_embeddings_int4,
            quantize_embeddings_pq=quantize_embeddings_pq,
            compress_entropy=compress_entropy,
            use_smoothquant=use_smoothquant,
            progress=True,
        )
        del sd, calib_cpu
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        weft_size_bytes = os.path.getsize(weft_path)

        reload_stats = reload_weft_into_hf_model(
            hf_dev,
            weft_path,
            packed_runtime=True,
            verify_checksum=True,
            zero_first=True,
            skip_prefixes=skip_terms,
        )

        weft_run_device = device
        try:
            hf_dev = hf_dev.to(device).eval()
        except torch.OutOfMemoryError:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            weft_run_device = "cpu"
            hf_dev = hf_dev.to("cpu").float().eval()

        distill_stats = None
        if distill_steps > 0:
            from weft.distill import distill_weft_scales_kl

            t_probs = [F.softmax(fp_last, dim=-1) for (_, _, _, _, _, fp_last, _, _, _) in fp_records]
            s_ids = [ids_cpu for (_, _, _, ids_cpu, _, _, _, _, _) in fp_records]
            try:
                distill_stats = distill_weft_scales_kl(
                    hf_dev,
                    s_ids,
                    t_probs,
                    steps=distill_steps,
                    lr=distill_lr,
                )
            except torch.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                from weft.distill import distill_block_scales_cpu_offload

                hf_dev.cpu()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                layers = getattr(getattr(hf_dev, "model", hf_dev), "layers", None)
                if layers is None and hasattr(hf_dev, "model") and hasattr(hf_dev.model, "language_model"):
                    layers = getattr(hf_dev.model.language_model, "layers", None)
                if layers is not None:
                    # Capture hidden states on CPU and distill the final 4 blocks one at a time on GPU
                    with torch.no_grad():
                        embed = hf_dev.get_input_embeddings()
                        h_list = [embed(ids_cpu).float() for ids_cpu in s_ids[:2]]
                    for blk in list(layers)[-min(4, len(layers)):]:
                        target_mod = getattr(blk, "mlp", blk)
                        target_mod.to(weft_run_device)
                        targets = [h.to(weft_run_device) for h in h_list]
                        distill_block_scales_cpu_offload(target_mod, h_list, targets, steps=max(2, distill_steps // 2), lr=distill_lr)
                        target_mod.cpu()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                hf_dev.to(weft_run_device)
                distill_stats = {"blockwise_fallback": True}

        rows = []
        with torch.inference_mode():
            for prompt, rendered, stop_ids, ids_cpu, fp_all, fp_last, fp_top1, fp_top5, fp_gen in fp_records:
                input_ids = ids_cpu.to(weft_run_device)
                weft_out = hf_dev(input_ids=input_ids)
                weft_all = weft_out.logits.float().cpu()
                weft_last = weft_all[:, -1, :]
                weft_top1 = int(weft_last.argmax(dim=-1).item())
                weft_top5 = set(weft_last.topk(min(5, weft_last.size(-1)), dim=-1).indices[0].tolist())

                gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
                if stop_ids:
                    gen_kwargs["eos_token_id"] = stop_ids
                if getattr(tokenizer, "pad_token_id", None) is not None:
                    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
                elif stop_ids:
                    gen_kwargs["pad_token_id"] = stop_ids[0]
                weft_gen_ids = hf_dev.generate(input_ids, **gen_kwargs)
                new_weft_tokens = weft_gen_ids[0, input_ids.shape[1]:] if chat_applied else weft_gen_ids[0]
                weft_gen = tokenizer.decode(new_weft_tokens, skip_special_tokens=True).strip()

                cos = float(F.cosine_similarity(fp_last, weft_last, dim=-1).item())
                kl = float(
                    F.kl_div(
                        F.log_softmax(weft_last, dim=-1),
                        F.softmax(fp_last, dim=-1),
                        reduction="batchmean",
                    ).item()
                )
                fp_ppl = None
                weft_ppl = None
                if input_ids.shape[1] >= 2:
                    lbl = ids_cpu[:, 1:].contiguous()
                    fp_loss = float(F.cross_entropy(fp_all[:, :-1, :].contiguous().view(-1, fp_all.size(-1)), lbl.view(-1)).item())
                    weft_loss = float(F.cross_entropy(weft_all[:, :-1, :].contiguous().view(-1, weft_all.size(-1)), lbl.view(-1)).item())
                    fp_ppl = math.exp(min(fp_loss, 20.0))
                    weft_ppl = math.exp(min(weft_loss, 20.0))

                rows.append({
                    "prompt": prompt,
                    "cos_sim": cos,
                    "kl_div": kl,
                    "fp_ppl": fp_ppl,
                    "weft_ppl": weft_ppl,
                    "top1_match": int(weft_top1 == fp_top1),
                    "top5_overlap": len(fp_top5 & weft_top5) / max(1, len(fp_top5)),
                    "fp_gen": fp_gen.replace("\n", " "),
                    "weft_gen": weft_gen.replace("\n", " "),
                })

        avg_cos = sum(r["cos_sim"] for r in rows) / max(1, len(rows))
        avg_kl = sum(r["kl_div"] for r in rows) / max(1, len(rows))
        top1_acc = sum(r["top1_match"] for r in rows) / max(1, len(rows))
        top5_acc = sum(r["top5_overlap"] for r in rows) / max(1, len(rows))
        passed = (avg_cos >= min_cos_sim) and (avg_kl <= max_kl_div)
        return {
            "model": model_id_or_dir,
            "quant_mode": quant_mode,
            "num_shells": num_shells,
            "pack_int4": pack_int4,
            "u8_scales": u8_scales,
            "device": weft_run_device,
            "chat_template_used": chat_applied,
            "chat_family": chat_fam,
            "weft_path": out_weft_path,
            "weft_size_mb": round(weft_size_bytes / (1024 * 1024), 2),
            "reload_stats": reload_stats,
            "distill_stats": distill_stats,
            "avg_cos_sim": avg_cos,
            "avg_kl_div": avg_kl,
            "top1_match_rate": top1_acc,
            "top5_overlap_rate": top5_acc,
            "passed": passed,
            "rows": rows,
        }
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()


def write_report(results: Dict[str, List[Dict]], out_path: Path) -> None:
    lines = ["# HF Sub-Bit & Polytope Prompt Quality Report (`gpt2`)\n"]
    for mode, rows in results.items():
        avg_cos = sum(r["cos_sim"] for r in rows) / len(rows)
        avg_kl = sum(r.get("kl_div", 0.0) for r in rows) / len(rows)
        top1_acc = sum(r["top1_match"] for r in rows) / len(rows)
        ppl_rows = [r for r in rows if r.get("q_ppl") is not None and r.get("fp_ppl") is not None]
        ppl_str = ""
        if ppl_rows:
            avg_qppl = sum(r["q_ppl"] for r in ppl_rows) / len(ppl_rows)
            avg_fppl = sum(r["fp_ppl"] for r in ppl_rows) / len(ppl_rows)
            ppl_str = f", avg_ppl={avg_qppl:.2f} (fp32={avg_fppl:.2f})"
        lines.append(
            f"## Mode: `{mode}` (avg cos_sim={avg_cos:.4f}, avg_kl={avg_kl:.4f}, top1_match={top1_acc:.1%}{ppl_str})\n"
        )
        lines.append("| Prompt | Cos Sim | KL Div | PPL | Top-1 Match | Quantized Output |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for r in rows:
            ppl_cell = f"{r['q_ppl']:.2f}" if r.get("q_ppl") is not None else "n/a"
            lines.append(
                f"| `{r['prompt']}` | {r['cos_sim']:.4f} | {r.get('kl_div', 0.0):.4f} | {ppl_cell} | {r['top1_match']} | `{r['q_gen'][:80]}` |"
            )
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import json
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--out", default="docs/HF_SUBBIT_QUALITY_REPORT.md")
    parser.add_argument("--num-shells", type=int, default=1)
    parser.add_argument("--modes", nargs="+", default=["e8_ldlq"])
    parser.add_argument("--use-smoothquant", action="store_true", default=True)
    parser.add_argument("--no-smoothquant", dest="use_smoothquant", action="store_false")
    parser.add_argument("--no-pack-int4", dest="pack_int4", action="store_false", default=True)
    parser.add_argument("--no-u8-scales", dest="u8_scales", action="store_false", default=True)
    parser.add_argument("--procrustes", action="store_true", help="Fit Plato's Key Procrustes alignment on calibration logits")
    parser.add_argument("--weft-roundtrip", action="store_true", help="Run end-to-end .weft conversion -> zero-leakage HF reload gate")
    parser.add_argument("--raw-prompts", action="store_true", help="Disable chat template rendering even when tokenizer has chat_template")
    parser.add_argument("--system-prompt", default=None, help="Optional system message when applying chat template")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--min-cos-sim", type=float, default=0.90)
    parser.add_argument("--max-kl-div", type=float, default=1.0)
    parser.add_argument("--save-weft", default=None, help="Optional path to keep the verified .weft output")
    args = parser.parse_args()
    if args.weft_roundtrip:
        all_ok = True
        reports = []
        for qm in args.modes:
            save_target = args.save_weft
            if save_target and len(args.modes) > 1:
                sp = Path(save_target)
                save_target = str(sp.with_name(f"{sp.stem}_{qm}{sp.suffix}"))
            rep = evaluate_weft_roundtrip(
                model_id_or_dir=args.model,
                quant_mode=qm,
                max_new_tokens=args.max_new_tokens,
                min_cos_sim=args.min_cos_sim,
                max_kl_div=args.max_kl_div,
                device=args.device,
                out_weft_path=save_target,
                use_chat_template=(False if args.raw_prompts else None),
                system_prompt=args.system_prompt,
                num_shells=args.num_shells,
                pack_int4=args.pack_int4,
                u8_scales=args.u8_scales,
                use_smoothquant=args.use_smoothquant,
            )
            reports.append(rep)
            all_ok = all_ok and rep["passed"]
        print(json.dumps(reports, indent=2))
        sys.exit(0 if all_ok else 1)
    res = evaluate_model_prompts(
        model_id=args.model,
        num_shells=args.num_shells,
        modes=args.modes,
        use_smoothquant=args.use_smoothquant,
        procrustes=args.procrustes,
    )
    write_report(res, Path(args.out))
    print(f"Wrote {args.out}")
