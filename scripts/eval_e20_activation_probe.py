#!/usr/bin/env python3
"""
E20 Closed-Form Activation-Weighted Residual Probe:
For each linear layer in Qwen2.5-0.5B-Instruct (ranks 64 and 128, adaptive_rank=False):
  A = W - W_0  (residual left by path 0)
  Z = (X X^T) / T + lambda * I  (regularized input covariance, X is d_in x T)
  L L^T = Z    (Cholesky)
  M = L^T A^T  -> SVD -> truncated rank-r optimum W_1* = V_r S_r U_r^T L^{-1}

Compares the activation-weighted error ||(W_1 - A) X||_F / ||A X||_F of:
  - current quantized Frobenius-fit W_1
  - closed-form weighted rank-r optimum W_1* (unquantized upper bound)
Reports spectrum / condition number of Z alongside captured energy.
"""
import json, math, os, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from weft.converter import factorize_linear_layer
from weft.dataset_loader import download_wikitext2

GROUPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def rec_path(wl, p, device):
    U_b = wl.unpack_bitboard(wl.u_packed[p], wl.rank).to(device=device, dtype=torch.float32)
    V_b = wl.unpack_bitboard(wl.v_packed[p], wl.rank).to(device=device, dtype=torch.float32)
    g = wl.scale_g[p].to(device=device, dtype=torch.float32).unsqueeze(0)
    l = wl.scale_l[p].to(device=device, dtype=torch.float32).unsqueeze(0)
    h = wl.scale_h[p].to(device=device, dtype=torch.float32).unsqueeze(1)
    return torch.matmul(U_b * h, (V_b * l).t() * g)


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, max_windows = 512, 16  # 8,192 calibration tokens
    ridge_frac = 1e-2  # lambda = ridge_frac * mean(diag(C))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_name)
    text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids = tok(text, return_tensors="pt").input_ids[0][: max_windows * seqlen]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()

    # Accumulate input covariance C = (1/T) sum x x^T per (layer, group) on GPU in float32
    cov = {}
    counts = {}
    hooks = []

    def make_hook(key):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])  # (T, d_in)
            c = x.t() @ x
            if key not in cov:
                cov[key] = c.cpu()
                counts[key] = x.shape[0]
            else:
                cov[key] += c.cpu()
                counts[key] += x.shape[0]
        return hook

    modules = []
    for li, layer in enumerate(model.model.layers):
        for g in GROUPS:
            parent = layer.self_attn if g in ["q_proj", "k_proj", "v_proj", "o_proj"] else layer.mlp
            mod = getattr(parent, g)
            key = (li, g)
            hooks.append(mod.register_forward_hook(make_hook(key)))
            modules.append((li, g, mod))

    t0 = time.time()
    with torch.no_grad():
        for w in range(max_windows):
            x = ids[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device)
            model(x)
    for h in hooks:
        h.remove()
    print(f"[calib] Collected {max_windows * seqlen:,} tokens covariance in {time.time() - t0:.1f}s")

    out = {
        "model": model_name,
        "calib_tokens": max_windows * seqlen,
        "ridge_frac": ridge_frac,
        "note": "Exact for regularized covariance Z = C + lambda*I; W_1* is unquantized rank-r upper bound.",
        "ranks": {},
    }

    for rank in [64, 128]:
        print(f"\n=== RANK {rank} (mean across 24 layers) ===")
        print(f"{'group':10s} {'cond(C)':>10s} {'cond(Z)':>10s} {'cap_frob':>10s} {'cap_opt*':>10s} {'delta':>9s} {'err_frob':>10s} {'err_opt*':>10s}")
        group_rows = []
        for g in GROUPS:
            conds_c, conds_z, caps_f, caps_o, errs_f, errs_o = [], [], [], [], [], []
            for li, gg, mod in modules:
                if gg != g:
                    continue
                W = mod.weight.data.float()
                C = (cov[(li, g)] / counts[(li, g)]).to(device=device, dtype=torch.float32)
                C = 0.5 * (C + C.t())
                evals_c = torch.linalg.eigvalsh(C)
                lam_min_c = max(evals_c[0].item(), 1e-30)
                lam_max_c = evals_c[-1].item()
                conds_c.append(lam_max_c / lam_min_c)

                lam = ridge_frac * float(torch.diag(C).mean().item())
                Z = C + lam * torch.eye(C.shape[0], device=device, dtype=torch.float32)
                evals_z = evals_c + lam
                conds_z.append((evals_z[-1] / evals_z[0].clamp_min(1e-30)).item())

                L = torch.linalg.cholesky(Z)

                wl = factorize_linear_layer(W, base_rank=rank, num_paths=2, itq_iterations=3, adaptive_rank=False)
                with torch.no_grad():
                    W0 = rec_path(wl, 0, device)
                    W1 = rec_path(wl, 1, device)
                    A = W - W0  # (d_out, d_in)

                    # Energy in Z-metric: ||B L||_F^2 = tr(B Z B^T)
                    AL = A @ L
                    e_tot = AL.pow(2).sum().item()

                    # Quantized Frobenius-fit W1
                    e_frob_rem = ((W1 - A) @ L).pow(2).sum().item()
                    cap_f = 1.0 - (e_frob_rem / max(e_tot, 1e-30))
                    err_f = math.sqrt(e_frob_rem / max(e_tot, 1e-30))

                    # Closed-form weighted rank-r optimum: M = L^T A^T = AL^T
                    # Tail energy past r is exact residual in Z-metric
                    sv = torch.linalg.svdvals(AL)
                    r = min(rank, sv.numel())
                    e_opt_cap = sv[:r].pow(2).sum().item()
                    cap_o = e_opt_cap / max(e_tot, 1e-30)
                    err_o = math.sqrt(max(1.0 - cap_o, 0.0))

                    caps_f.append(cap_f)
                    caps_o.append(cap_o)
                    errs_f.append(err_f)
                    errs_o.append(err_o)
                del wl

            n = len(caps_f)
            row = {
                "group": g,
                "cond_C_mean": sum(conds_c) / n,
                "cond_Z_mean": sum(conds_z) / n,
                "captured_frob_fit": sum(caps_f) / n,
                "captured_opt_unquant": sum(caps_o) / n,
                "delta_captured": (sum(caps_o) - sum(caps_f)) / n,
                "rel_err_frob_fit": sum(errs_f) / n,
                "rel_err_opt_unquant": sum(errs_o) / n,
            }
            group_rows.append(row)
            print(f"{g:10s} {row['cond_C_mean']:10.1e} {row['cond_Z_mean']:10.1e} {row['captured_frob_fit']:10.4f} {row['captured_opt_unquant']:10.4f} {row['delta_captured']:+9.4f} {row['rel_err_frob_fit']:10.4f} {row['rel_err_opt_unquant']:10.4f}")
        out["ranks"][str(rank)] = group_rows

    out_path = "results/e20_activation_probe_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
