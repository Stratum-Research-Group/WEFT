#!/usr/bin/env python3
"""
3-bit Full-Rank Quantizer Comparison on Qwen/Qwen2.5-0.5B-Instruct:
Invocation:
  .venv/bin/python scripts/eval_3bit_quant_compare.py

Arms (all 3-bit symmetric, embed_tokens/lm_head/norms kept FP16, 128 WikiText-2 windows):
  1. group-wise RTN g=128 (control)
  2. group-wise RTN g=64  (control)
  3. activation-weighted 3-bit error compensation (GPTQ-style using Z = C + lambda*I) g=128
  4. activation-weighted 3-bit error compensation (GPTQ-style using Z = C + lambda*I) g=64
"""
import json, math, os, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from weft.dataset_loader import download_wikitext2

GROUPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@torch.no_grad()
def eval_ppl(model, ids, seqlen, device):
    n_windows = ids.numel() // seqlen
    total_nll, total_tok = 0.0, 0
    for w in range(n_windows):
        x = ids[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device)
        logits = model(x).logits.float()
        total_nll += nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum").item()
        total_tok += x.numel() - 1
    mean_nll = total_nll / total_tok
    return mean_nll, math.exp(mean_nll)


def rtn_group_sym(W: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    m, n = W.shape
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        Wp = nn.functional.pad(W, (0, pad))
    else:
        Wp = W
    Wg = Wp.view(m, -1, group_size)
    scale = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.round(Wg / scale).clamp(qmin, qmax)
    return (q * scale).view(m, -1)[:, :n]


def gptq_sym_group(W: torch.Tensor, H: torch.Tensor, bits: int, group_size: int, damp: float = 0.01) -> torch.Tensor:
    """Minimal exact GPTQ-style sequential error compensation using Z = H + damp*mean(diag(H))*I."""
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    m, n = W.shape
    W = W.clone().float()
    H = H.clone().float()
    H = 0.5 * (H + H.t())
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    percdamp = damp * torch.mean(torch.diag(H))
    idx = torch.arange(n, device=W.device)
    H[idx, idx] += percdamp

    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    blocksize = group_size
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        # Compute symmetric group scale from current block weights
        scale = W1.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax

        for i in range(count):
            w = W1[:, i:i+1]
            d = Hinv1[i, i]
            q = torch.round(w / scale).clamp(qmin, qmax) * scale
            Q1[:, i:i+1] = q
            err = (w - q) / d
            if i + 1 < count:
                W1[:, i+1:] -= err * Hinv1[i:i+1, i+1:]
            Err1[:, i:i+1] = err

        Q[:, i1:i2] = Q1
        if i2 < n:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, eval_windows, calib_windows = 512, 128, 16
    bits = 3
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

    t0 = time.time()
    with torch.no_grad():
        for w in range(calib_windows):
            model(ids_calib[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device))
    for h in hooks:
        h.remove()
    print(f"[calib] Collected {calib_windows * seqlen:,} tokens in {time.time() - t0:.1f}s")

    results = []
    for name, fn, gsize in [
        ("rtn_g128", lambda W, H: rtn_group_sym(W, bits, 128), 128),
        ("rtn_g64",  lambda W, H: rtn_group_sym(W, bits, 64), 64),
        ("act_comp_g128", lambda W, H: gptq_sym_group(W, H, bits, 128), 128),
        ("act_comp_g64",  lambda W, H: gptq_sym_group(W, H, bits, 64), 64),
    ]:
        t0 = time.time()
        total_scales = 0
        with torch.no_grad():
            for i, (li, g, mod) in enumerate(modules):
                W = orig[i].to(device).float()
                H = cov[(li, g)].to(device=device, dtype=torch.float32)
                Wq = fn(W, H)
                mod.weight.data.copy_(Wq.to(torch.float16))
                m, n = W.shape
                total_scales += m * ((n + gsize - 1) // gsize)
        nll, ppl = eval_ppl(model, ids_eval, seqlen, device)
        eff_bpw = bits + (16.0 * total_scales) / total_params
        ratio = 16.0 / eff_bpw
        print(f"[{name:13s}] eff_bpw={eff_bpw:.4f} ratio={ratio:.3f}x PPL={ppl:12.4f} NLL={nll:.6f} dNLL={nll-base_nll:+.4f} ({time.time()-t0:.1f}s)")
        results.append({
            "arm": name, "bits": bits, "group_size": gsize,
            "eff_bpw": eff_bpw, "comp_ratio": ratio,
            "ppl": ppl, "mean_nll": nll, "delta_nll_vs_fp16": nll - base_nll,
        })

    out_path = "results/e20_3bit_quant_compare_2027-01-02.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "command": ".venv/bin/python scripts/eval_3bit_quant_compare.py",
            "seqlen": seqlen, "eval_windows": eval_windows, "calib_tokens": calib_windows * seqlen,
            "fp16": {"ppl": base_ppl, "mean_nll": base_nll},
            "arms": results,
        }, f, indent=2)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
