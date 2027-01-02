#!/usr/bin/env python3
"""
E20 QAT Control Experiment: 3-bit g=16 STE QAT (from gptq_3b_g16) vs matched-step FP16 fine-tune.
Invocation:
  PYTHONPATH=. .venv/bin/python scripts/eval_qat_3b_g16_vs_fp16.py

Protocol:
  - Train split: WikiText-2-raw 'train' (disjoint from eval)
  - Eval split:  WikiText-2-raw 'test', 128 non-overlapping windows, seqlen=512
  - Estimator:   Straight-Through Estimator (STE) for symmetric 3-bit group-wise (g=16) quantization
  - Control:     FP16 full-precision fine-tune for exact same steps, batches, lr, and optimizer
"""
import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from weft.dataset_loader import download_wikitext2
from scripts.eval_3bit_quant_compare import eval_ppl, gptq_sym_group, GROUPS


def ste_quant_sym_group(W: torch.Tensor, scale: torch.Tensor, bits: int = 3, group_size: int = 16) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    m, n = W.shape
    pad = (group_size - (n % group_size)) % group_size
    Wp = F.pad(W, (0, pad)) if pad else W
    Wg = Wp.view(m, -1, group_size)
    q = torch.round(Wg / scale).clamp(qmin, qmax) * scale
    Wq = q.view(m, -1)[:, :n]
    # Straight-Through Estimator: forward uses Wq, backward passes grad straight through to W
    return W + (Wq - W).detach()


class STEQATLinear(nn.Module):
    def __init__(self, orig_linear: nn.Linear, W_init: torch.Tensor, bits: int = 3, group_size: int = 16):
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.weight = nn.Parameter(W_init.clone().to(orig_linear.weight.dtype))
        self.bias = nn.Parameter(orig_linear.bias.data.clone()) if orig_linear.bias is not None else None
        qmax = (1 << (bits - 1)) - 1
        m, n = W_init.shape
        pad = (group_size - (n % group_size)) % group_size
        Wp = F.pad(W_init.float(), (0, pad)) if pad else W_init.float()
        Wg = Wp.view(m, -1, group_size)
        scale = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        self.register_buffer("scale", scale.to(orig_linear.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Wq = ste_quant_sym_group(self.weight.float(), self.scale.float(), self.bits, self.group_size).to(x.dtype)
        return F.linear(x, Wq, self.bias)


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, eval_windows, calib_windows = 512, 128, 16
    steps, lr, seed = 60, 1e-5, 42
    bits, group_size = 3, 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)

    test_text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids_test = tok(test_text, return_tensors="pt").input_ids[0][: eval_windows * seqlen]

    train_text = open(download_wikitext2("train"), encoding="utf-8").read()
    ids_train = tok(train_text, return_tensors="pt").input_ids[0]
    n_train_win = ids_train.numel() // seqlen
    perm = torch.randperm(n_train_win)[:steps]
    train_batches = [ids_train[i * seqlen:(i + 1) * seqlen].unsqueeze(0) for i in perm]

    # --- Original FP16 baseline ---
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()
    base_nll, base_ppl = eval_ppl(model, ids_test, seqlen, device)
    print(f"[FP16 baseline (test)] PPL={base_ppl:9.4f}  NLL={base_nll:.6f}")

    # Collect calibration Hessian on train split (disjoint from test)
    cov, hooks = {}, []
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
    with torch.no_grad():
        for w in range(calib_windows):
            model(ids_train[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device))
    for h in hooks:
        h.remove()

    # --- Arm A: Matched-step FP16/BF16 fine-tune control ---
    model_fp = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    model_fp.train()
    opt_fp = torch.optim.AdamW(model_fp.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for step, batch in enumerate(train_batches):
        x = batch.to(device)
        opt_fp.zero_grad(set_to_none=True)
        loss = model_fp(x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_fp.parameters(), 1.0)
        opt_fp.step()
    model_fp.eval()
    fp_ft_nll, fp_ft_ppl = eval_ppl(model_fp, ids_test, seqlen, device)
    print(f"[FP16 FT {steps}s (test)] PPL={fp_ft_ppl:9.4f}  NLL={fp_ft_nll:.6f}  dNLL_vs_base={fp_ft_nll-base_nll:+.4f} ({time.time()-t0:.1f}s)")
    del model_fp, opt_fp
    torch.cuda.empty_cache()

    # --- Arm B: 3-bit g=16 STE QAT initialized from gptq_3b_g16 ---
    gptq_init = {}
    for li, layer in enumerate(model.model.layers):
        for g in GROUPS:
            parent = layer.self_attn if g in ["q_proj","k_proj","v_proj","o_proj"] else layer.mlp
            mod = getattr(parent, g)
            W = mod.weight.data.to(device).float()
            H = cov[(li, g)].to(device=device, dtype=torch.float32)
            Wq = gptq_sym_group(W, H, bits, group_size)
            gptq_init[(li, g)] = Wq.cpu()

    # Replace linear modules with STEQATLinear (bfloat16 master weights for stable AdamW)
    model = model.to(torch.bfloat16)
    for li, layer in enumerate(model.model.layers):
        for g in GROUPS:
            parent = layer.self_attn if g in ["q_proj","k_proj","v_proj","o_proj"] else layer.mlp
            mod = getattr(parent, g)
            setattr(parent, g, STEQATLinear(mod, gptq_init[(li, g)].to(device), bits, group_size).to(device))

    model.eval()
    qat0_nll, qat0_ppl = eval_ppl(model, ids_test, seqlen, device)
    print(f"[QAT 0s  (test)] PPL={qat0_ppl:9.4f}  NLL={qat0_nll:.6f}  dNLL_vs_base={qat0_nll-base_nll:+.4f}")

    model.train()
    opt_q = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for step, batch in enumerate(train_batches):
        x = batch.to(device)
        opt_q.zero_grad(set_to_none=True)
        loss = model(x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_q.step()
    model.eval()
    qat_nll, qat_ppl = eval_ppl(model, ids_test, seqlen, device)
    print(f"[QAT {steps}s (test)] PPL={qat_ppl:9.4f}  NLL={qat_nll:.6f}  dNLL_vs_base={qat_nll-base_nll:+.4f}  dNLL_vs_fpft={qat_nll-fp_ft_nll:+.4f} ({time.time()-t0:.1f}s)")

    out_path = "results/e20_qat_3b_g16_vs_fp16_2027-01-02.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "command": "PYTHONPATH=. .venv/bin/python scripts/eval_qat_3b_g16_vs_fp16.py",
            "train_split": "wikitext-2-raw train",
            "eval_split": "wikitext-2-raw test",
            "eval_windows": eval_windows,
            "seqlen": seqlen,
            "estimator": "Straight-Through Estimator (STE), symmetric 3-bit, group_size=16, fixed FP16 group scales from gptq_3b_g16",
            "steps": steps,
            "lr": lr,
            "seed": seed,
            "fp16_baseline": {"ppl": base_ppl, "mean_nll": base_nll},
            "fp16_finetune": {"ppl": fp_ft_ppl, "mean_nll": fp_ft_nll, "delta_nll_vs_base": fp_ft_nll - base_nll},
            "qat_init_gptq_3b_g16": {"ppl": qat0_ppl, "mean_nll": qat0_nll, "delta_nll_vs_base": qat0_nll - base_nll},
            "qat_after_steps": {
                "ppl": qat_ppl, "mean_nll": qat_nll,
                "delta_nll_vs_base": qat_nll - base_nll,
                "delta_nll_vs_fp16_ft": qat_nll - fp_ft_nll,
                "delta_nll_vs_init": qat_nll - qat0_nll,
                "clears_0_2_nats": (qat_nll - base_nll) <= 0.2,
            },
        }, f, indent=2)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
