#!/usr/bin/env python3
"""
E20 Z-Optimal vs Frobenius Quantized PPL Gate (3-Family + k_proj check):
Invocation:
  .venv/bin/python scripts/eval_e20_zopt_ppl.py

Validates whether captured energy in the regularized activation covariance
metric Z = C + lambda * I (ridge_frac=1e-2, 8,192 calibration tokens) tracks
downstream WikiText-2 PPL (128 non-overlapping windows, seqlen=512).
For each rank in [64, 128] (adaptive_rank=False):
  - Quantized Frobenius baseline: W_0 + W_1 (all layers)
  - All Z-optimal quantized:      W_0 + W_1*_q (all layers)
  - Per-family swaps (score, value, mlp) from W_1 -> W_1*_q
  - Single-group k_proj falsification row (smallest delta_q = +0.065 at r64)
"""
import json, math, os, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from weft.converter import factorize_linear_layer
from weft.dataset_loader import download_wikitext2

FAMILIES = {
    "score": ["q_proj", "k_proj"],
    "value": ["v_proj", "o_proj"],
    "mlp":   ["gate_proj", "up_proj", "down_proj"],
}
ALL_GROUPS = [g for gs in FAMILIES.values() for g in gs]


def rec_path(wl, p, device):
    U_b = wl.unpack_bitboard(wl.u_packed[p], wl.rank).to(device=device, dtype=torch.float32)
    V_b = wl.unpack_bitboard(wl.v_packed[p], wl.rank).to(device=device, dtype=torch.float32)
    g = wl.scale_g[p].to(device=device, dtype=torch.float32).unsqueeze(0)
    l = wl.scale_l[p].to(device=device, dtype=torch.float32).unsqueeze(0)
    h = wl.scale_h[p].to(device=device, dtype=torch.float32).unsqueeze(1)
    return torch.matmul(U_b * h, (V_b * l).t() * g)


@torch.no_grad()
def eval_ppl(model, input_ids: torch.Tensor, seqlen: int, device) -> dict:
    n_windows = input_ids.numel() // seqlen
    total_nll, total_tok = 0.0, 0
    for w in range(n_windows):
        x = input_ids[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device)
        logits = model(x).logits.float()
        total_nll += nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum").item()
        total_tok += x.numel() - 1
    mean_nll = total_nll / total_tok
    return {"mean_nll": mean_nll, "ppl": math.exp(mean_nll), "predicted_tokens": total_tok}


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, eval_windows, calib_windows, ridge_frac = 512, 128, 16, 1e-2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_name)
    text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids_full = tok(text, return_tensors="pt").input_ids[0]
    ids_eval = ids_full[: eval_windows * seqlen]
    ids_calib = ids_full[: calib_windows * seqlen]

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()

    cov, counts, hooks, modules = {}, {}, [], []

    def make_hook(key):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            c = x.t() @ x
            if key not in cov:
                cov[key] = c.cpu()
                counts[key] = x.shape[0]
            else:
                cov[key] += c.cpu()
                counts[key] += x.shape[0]
        return hook

    for li, layer in enumerate(model.model.layers):
        for g in ALL_GROUPS:
            parent = layer.self_attn if g in ["q_proj", "k_proj", "v_proj", "o_proj"] else layer.mlp
            mod = getattr(parent, g)
            hooks.append(mod.register_forward_hook(make_hook((li, g))))
            modules.append((li, g, mod))

    orig_weights = {i: mod.weight.data.cpu().clone() for i, (_, _, mod) in enumerate(modules)}

    t0 = time.time()
    with torch.no_grad():
        for w in range(calib_windows):
            model(ids_calib[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device))
    for h in hooks:
        h.remove()
    print(f"[calib] Collected {calib_windows * seqlen:,} tokens in {time.time() - t0:.1f}s")

    out = {
        "model": model_name,
        "command": ".venv/bin/python scripts/eval_e20_zopt_ppl.py",
        "seqlen": seqlen,
        "eval_windows": eval_windows,
        "calib_tokens": calib_windows * seqlen,
        "ridge_frac": ridge_frac,
        "adaptive_rank": False,
        "ranks": {},
    }

    for rank in [64, 128]:
        print(f"\n=== RANK {rank} (Frobenius W_0+W_1 vs Z-optimal W_0+W_1*_q) ===")
        cache_frob, cache_zopt = {}, {}
        t0 = time.time()
        for i, (li, g, mod) in enumerate(modules):
            W = orig_weights[i].to(device).float()
            C = (cov[(li, g)] / counts[(li, g)]).to(device=device, dtype=torch.float32)
            C = 0.5 * (C + C.t())
            lam = ridge_frac * float(torch.diag(C).mean().item())
            Z = C + lam * torch.eye(C.shape[0], device=device, dtype=torch.float32)
            L = torch.linalg.cholesky(Z)

            wl = factorize_linear_layer(W, base_rank=rank, num_paths=2, itq_iterations=3, adaptive_rank=False)
            with torch.no_grad():
                W0 = rec_path(wl, 0, device)
                W1 = rec_path(wl, 1, device)
                A = W - W0
                r = min(rank, min(A.shape))
                AL = A @ L
                U, S, Vh = torch.linalg.svd(AL, full_matrices=False)
                AL_r = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
                W1_opt = torch.linalg.solve_triangular(L.t(), AL_r.t(), upper=True).t()
            del wl

            wl_opt = factorize_linear_layer(W1_opt, base_rank=rank, num_paths=1, itq_iterations=3, adaptive_rank=False)
            with torch.no_grad():
                W1_opt_q = wl_opt.reconstruct_weight().to(device=device, dtype=torch.float32)
                cache_frob[i] = (W0 + W1).to(torch.float16).cpu()
                cache_zopt[i] = (W0 + W1_opt_q).to(torch.float16).cpu()
            del wl_opt
        print(f"[rank {rank}] Built caches in {time.time() - t0:.1f}s")

        # All Frobenius baseline
        with torch.no_grad():
            for i, (_, _, mod) in enumerate(modules):
                mod.weight.data.copy_(cache_frob[i].to(device))
        base = eval_ppl(model, ids_eval, seqlen, device)
        print(f"[all-frob ] PPL={base['ppl']:11.2f} NLL={base['mean_nll']:.6f}")

        # All Z-optimal quantized
        with torch.no_grad():
            for i, (_, _, mod) in enumerate(modules):
                mod.weight.data.copy_(cache_zopt[i].to(device))
        all_z = eval_ppl(model, ids_eval, seqlen, device)
        print(f"[all-zopt ] PPL={all_z['ppl']:11.2f} NLL={all_z['mean_nll']:.6f}  dNLL={all_z['mean_nll']-base['mean_nll']:+.4f}")

        # Restore all-frob, run family swaps + k_proj falsification row
        with torch.no_grad():
            for i, (_, _, mod) in enumerate(modules):
                mod.weight.data.copy_(cache_frob[i].to(device))

        swaps = []
        targets = [(f, gs) for f, gs in FAMILIES.items()] + [("k_proj_only", ["k_proj"])]
        for label, gs in targets:
            idxs = [i for i, (_, g, _) in enumerate(modules) if g in gs]
            with torch.no_grad():
                for i in idxs:
                    modules[i][2].weight.data.copy_(cache_zopt[i].to(device))
            res = eval_ppl(model, ids_eval, seqlen, device)
            with torch.no_grad():
                for i in idxs:
                    modules[i][2].weight.data.copy_(cache_frob[i].to(device))
            dnll = res["mean_nll"] - base["mean_nll"]
            swaps.append({"target": label, "groups": gs, "ppl": res["ppl"], "mean_nll": res["mean_nll"], "delta_nll_vs_frob": dnll})
            print(f"[{label:11s}] PPL={res['ppl']:11.2f} NLL={res['mean_nll']:.6f}  dNLL={dnll:+.4f}")

        out["ranks"][str(rank)] = {
            "all_frob": base,
            "all_zopt": {**all_z, "delta_nll_vs_frob": all_z["mean_nll"] - base["mean_nll"]},
            "swaps": swaps,
        }

    out_path = "results/e20_zopt_ppl_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
