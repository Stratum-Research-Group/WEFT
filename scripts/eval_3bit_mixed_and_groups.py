#!/usr/bin/env python3
"""
E20 Finer Groups (g=32, g=16) and Value-Path Mixed Precision (4-bit v/o, 3-bit rest)
using sequential Cholesky-inverse GPTQ (gptq_sym_group).
Invocation:
  .venv/bin/python scripts/eval_3bit_mixed_and_groups.py

Gates:
  - ΔNLL <= 1.0 nat  : gate for proceeding to QAT
  - ΔNLL <= 0.2 nats : bar for claiming quality-preserving
"""
import json, math, os, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from weft.dataset_loader import download_wikitext2
from scripts.eval_3bit_quant_compare import eval_ppl, gptq_sym_group, GROUPS


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, eval_windows, calib_windows = 512, 128, 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_name)
    text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids_full = tok(text, return_tensors="pt").input_ids[0]
    ids_eval = ids_full[: eval_windows * seqlen]
    ids_calib = ids_full[: calib_windows * seqlen]

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()
    base_nll, base_ppl = eval_ppl(model, ids_eval, seqlen, device)
    print(f"[FP16 full] PPL={base_ppl:10.4f}  NLL={base_nll:.6f}")

    cov, hooks, modules = {}, [], []
    def make_hook(key):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            c = (x.t() @ x).cpu()
            cov[key] = c if key not in cov else cov[key] + c
        return hook

    for li, layer in enumerate(model.model.layers):
        for g in GROUPS:
            mod = getattr(layer.self_attn if g in ["q_proj","k_proj","v_proj","o_proj"] else layer.mlp, g)
            hooks.append(mod.register_forward_hook(make_hook((li, g))))
            modules.append((li, g, mod))

    orig = {i: mod.weight.data.cpu().clone() for i, (_, _, mod) in enumerate(modules)}
    total_params = sum(orig[i].numel() for i in orig)

    with torch.no_grad():
        for w in range(calib_windows):
            model(ids_calib[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device))
    for h in hooks:
        h.remove()

    arms = [
        ("gptq_3b_g32",       lambda g: (3, 32)),
        ("gptq_3b_g16",       lambda g: (3, 16)),
        ("gptq_mp_vo4_g128",  lambda g: (4, 128) if g in ["v_proj", "o_proj"] else (3, 128)),
        ("gptq_mp_vo4_g64",   lambda g: (4, 64)  if g in ["v_proj", "o_proj"] else (3, 64)),
    ]

    results = []
    for name, cfg_fn in arms:
        t0 = time.time()
        total_bits = 0.0
        with torch.no_grad():
            for i, (li, g, mod) in enumerate(modules):
                b, gs = cfg_fn(g)
                W = orig[i].to(device).float()
                H = cov[(li, g)].to(device=device, dtype=torch.float32)
                Wq = gptq_sym_group(W, H, b, gs)
                mod.weight.data.copy_(Wq.to(torch.float16))
                m, n = W.shape
                n_scales = m * ((n + gs - 1) // gs)
                total_bits += b * (m * n) + 16.0 * n_scales
        nll, ppl = eval_ppl(model, ids_eval, seqlen, device)
        eff_bpw = total_bits / total_params
        ratio = 16.0 / eff_bpw
        dnll = nll - base_nll
        gate = "PASS_QAT" if dnll <= 1.0 else "ABOVE_1.0"
        if dnll <= 0.2:
            gate = "PASS_0.2"
        print(f"[{name:17s}] eff_bpw={eff_bpw:.4f} ratio={ratio:.3f}x PPL={ppl:9.4f} NLL={nll:.6f} dNLL={dnll:+.4f} [{gate}] ({time.time()-t0:.1f}s)")
        results.append({
            "arm": name, "eff_bpw": eff_bpw, "comp_ratio": ratio,
            "ppl": ppl, "mean_nll": nll, "delta_nll_vs_fp16": dnll, "gate": gate,
        })

    out_path = "results/e20_3bit_mixed_and_groups_2027-01-02.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "command": ".venv/bin/python scripts/eval_3bit_mixed_and_groups.py",
            "seqlen": seqlen, "eval_windows": eval_windows, "calib_tokens": calib_windows * seqlen,
            "gates": {"qat_gate_nats": 1.0, "quality_preserving_nats": 0.2},
            "fp16": {"ppl": base_ppl, "mean_nll": base_nll},
            "arms": results,
        }, f, indent=2)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
