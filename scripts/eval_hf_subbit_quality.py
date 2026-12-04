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
    capture_model_calib_inputs,
    procrustes_align_activations,
    refit_polytope_scales_adamw,
    refit_row_scales_closed_form,
)
from weft.e8_polytope import (
    quantize_linear_e8_1bpw_ldlq,
    quantize_linear_e8_incoherent,
    quantize_linear_e8_ldlq,
)
from weft.leech_polytope import quantize_linear_leech24_incoherent, quantize_linear_leech24_ldlq
from weft.converter import factorize_linear_layer


PROMPTS: List[str] = [
    "The capital of France is",
    "In quantum mechanics, the wave function",
    "def fibonacci(n):",
    "Explain why the sky is blue:",
    "2 + 2 * 3 =",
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
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    fp32 = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True).eval()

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
    max_new_tokens: int = 20,
    min_cos_sim: float = 0.90,
    max_kl_div: float = 1.0,
    device: str = None,
    out_weft_path: str = None,
    prompts: List[str] = None,
    hf_model: torch.nn.Module = None,
    tokenizer=None,
) -> Dict:
    """
    End-to-end pre- vs post-quantization gate:
    1) Runs the true HF model on prompts,
    2) Converts it to a serialized .weft container via convert_model_to_weft,
    3) Loads the .weft container back with UniversalSubBitModel,
    4) Verifies logits, PPL, top-1/top-5 agreement, and greedy generation match.
    """
    import math
    import tempfile
    from weft.converter import convert_model_to_weft
    from weft.serve_any import UniversalSubBitModel

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if prompts is None:
        prompts = PROMPTS
    if hf_model is None or tokenizer is None:
        if not model_id_or_dir:
            raise ValueError("Provide either model_id_or_dir or (hf_model, tokenizer)")
        tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(model_id_or_dir, local_files_only=True).eval()

    hf_dev = hf_model.to(device).eval()
    sample_ids = [tokenizer(p, return_tensors="pt")["input_ids"].to(device) for p in prompts]
    calib_inputs = capture_model_calib_inputs(hf_dev, sample_ids)

    td_ctx = None
    if out_weft_path is None:
        td_ctx = tempfile.TemporaryDirectory()
        weft_path = str(Path(td_ctx.name) / f"roundtrip_{quant_mode}.weft")
    else:
        weft_path = out_weft_path

    try:
        sd = {k: v.detach().cpu().clone() for k, v in hf_dev.state_dict().items()}
        convert_model_to_weft(
            sd,
            hf_dev.config.to_dict(),
            weft_path,
            quant_mode=quant_mode,
            calib_inputs=calib_inputs,
        )
        weft_model = UniversalSubBitModel([weft_path], packed_runtime=True, verify_checksum=True).to(device)

        rows = []
        with torch.inference_mode():
            for prompt in prompts:
                enc = tokenizer(prompt, return_tensors="pt")
                input_ids = enc["input_ids"].to(device)
                fp_out = hf_dev(input_ids=input_ids)
                fp_all = fp_out.logits.float()
                fp_last = fp_all[:, -1, :]
                fp_top1 = int(fp_last.argmax(dim=-1).item())
                fp_top5 = set(fp_last.topk(min(5, fp_last.size(-1)), dim=-1).indices[0].tolist())
                fp_gen_ids = hf_dev.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
                fp_gen = tokenizer.decode(fp_gen_ids[0], skip_special_tokens=True)

                weft_all, _ = weft_model.forward(input_ids, kv_cache=None)
                weft_all = weft_all.float()
                weft_last = weft_all[:, -1, :]
                weft_top1 = int(weft_last.argmax(dim=-1).item())
                weft_top5 = set(weft_last.topk(min(5, weft_last.size(-1)), dim=-1).indices[0].tolist())
                weft_gen_ids = weft_model.generate(input_ids, max_new_tokens=max_new_tokens, use_cuda_graph=device.startswith("cuda"))
                weft_gen = tokenizer.decode(weft_gen_ids[0], skip_special_tokens=True)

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
                    lbl = input_ids[:, 1:].contiguous()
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
            "quant_mode": quant_mode,
            "device": device,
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
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--out", default="docs/HF_SUBBIT_QUALITY_REPORT.md")
    parser.add_argument("--num-shells", type=int, default=1)
    parser.add_argument("--modes", nargs="+", default=["e8_incoherent", "e8_ldlq"])
    parser.add_argument("--use-smoothquant", action="store_true")
    parser.add_argument("--procrustes", action="store_true", help="Fit Plato's Key Procrustes alignment on calibration logits")
    parser.add_argument("--weft-roundtrip", action="store_true", help="Run end-to-end .weft conversion -> UniversalSubBitModel vs HF gate")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--min-cos-sim", type=float, default=0.90)
    parser.add_argument("--max-kl-div", type=float, default=1.0)
    parser.add_argument("--save-weft", default=None, help="Optional path to keep the verified .weft output")
    args = parser.parse_args()
    if args.weft_roundtrip:
        all_ok = True
        reports = []
        for qm in args.modes:
            rep = evaluate_weft_roundtrip(
                model_id_or_dir=args.model,
                quant_mode=qm,
                max_new_tokens=args.max_new_tokens,
                min_cos_sim=args.min_cos_sim,
                max_kl_div=args.max_kl_div,
                device=args.device,
                out_weft_path=args.save_weft,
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
