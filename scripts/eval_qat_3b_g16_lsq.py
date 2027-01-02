#!/usr/bin/env python3
"""
E20 LSQ-style Learned-Scales QAT Experiment (3-bit g=16, 60 steps, matched control).
Invocation:
  PYTHONPATH=. .venv/bin/python scripts/eval_qat_3b_g16_lsq.py

Identical to eval_qat_3b_g16_vs_fp16.py except self.scale is an nn.Parameter
(LSQ-style gradient scaling g = 1 / sqrt(group_size * qmax)) instead of a fixed buffer.
"""
import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from weft.dataset_loader import download_wikitext2
from scripts.eval_3bit_quant_compare import eval_ppl, gptq_sym_group, GROUPS


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def lsq_quant_sym_group(W: torch.Tensor, scale: torch.Tensor, bits: int = 3, group_size: int = 16) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    m, n = W.shape
    pad = (group_size - (n % group_size)) % group_size
    Wp = F.pad(W, (0, pad)) if pad else W
    Wg = Wp.view(m, -1, group_size)
    s = grad_scale(scale.abs().clamp_min(1e-6), 1.0 / math.sqrt(group_size * qmax))
    w_s = Wg / s
    w_c = w_s.clamp(qmin, qmax)
    w_q = w_c + (torch.round(w_c) - w_c).detach()
    Wq = (w_q * s).view(m, -1)[:, :n]
    return Wq


class LSQQATLinear(nn.Module):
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
        scale = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
        self.scale = nn.Parameter(scale.to(orig_linear.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Wq = lsq_quant_sym_group(self.weight.float(), self.scale.float(), self.bits, self.group_size).to(x.dtype)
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

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()
    base_nll, base_ppl = eval_ppl(model, ids_test, seqlen, device)
    print(f"[FP16 baseline (test)] PPL={base_ppl:9.4f}  NLL={base_nll:.6f}")

    # Collect calibration Hessian on train split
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

    # GPTQ init
    gptq_init = {}
    for li, layer in enumerate(model.model.layers):
        for g in GROUPS:
            parent = layer.self_attn if g in ["q_proj","k_proj","v_proj","o_proj"] else layer.mlp
            mod = getattr(parent, g)
            W = mod.weight.data.to(device).float()
            H = cov[(li, g)].to(device=device, dtype=torch.float32)
            gptq_init[(li, g)] = gptq_sym_group(W, H, bits, group_size).cpu()

    # Swap to LSQQATLinear with bfloat16 master weights + learnable scales
    model = model.to(torch.bfloat16)
    for li, layer in enumerate(model.model.layers):
        for g in GROUPS:
            parent = layer.self_attn if g in ["q_proj","k_proj","v_proj","o_proj"] else layer.mlp
            mod = getattr(parent, g)
            setattr(parent, g, LSQQATLinear(mod, gptq_init[(li, g)].to(device), bits, group_size).to(device))

    model.eval()
    init_nll, init_ppl = eval_ppl(model, ids_test, seqlen, device)
    print(f"[LSQ 0s  (test)] PPL={init_ppl:9.4f}  NLL={init_nll:.6f}  dNLL_vs_base={init_nll-base_nll:+.4f}")

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for step, batch in enumerate(train_batches):
        x = batch.to(device)
        opt.zero_grad(set_to_none=True)
        loss = model(x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    lsq_nll, lsq_ppl = eval_ppl(model, ids_test, seqlen, device)
    print(f"[LSQ {steps}s (test)] PPL={lsq_ppl:9.4f}  NLL={lsq_nll:.6f}  dNLL_vs_base={lsq_nll-base_nll:+.4f}  dNLL_vs_init={lsq_nll-init_nll:+.4f} ({time.time()-t0:.1f}s)")

    out_path = "results/e20_qat_3b_g16_lsq_2027-01-02.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "command": "PYTHONPATH=. .venv/bin/python scripts/eval_qat_3b_g16_lsq.py",
            "train_split": "wikitext-2-raw train",
            "eval_split": "wikitext-2-raw test",
            "eval_windows": eval_windows,
            "seqlen": seqlen,
            "estimator": "LSQ-style learned scales + STE weights, symmetric 3-bit, group_size=16, bfloat16 master weights",
            "steps": steps,
            "lr": lr,
            "seed": seed,
            "fp16_baseline": {"ppl": base_ppl, "mean_nll": base_nll},
            "lsq_init": {"ppl": init_ppl, "mean_nll": init_nll, "delta_nll_vs_base": init_nll - base_nll},
            "lsq_after_steps": {
                "ppl": lsq_ppl, "mean_nll": lsq_nll,
                "delta_nll_vs_base": lsq_nll - base_nll,
                "delta_nll_vs_init": lsq_nll - init_nll,
                "clears_0_2_nats": (lsq_nll - base_nll) <= 0.2,
            },
        }, f, indent=2)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
