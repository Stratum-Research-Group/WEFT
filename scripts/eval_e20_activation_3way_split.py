#!/usr/bin/env python3
"""
E20 3-Way Split of Activation-Weighted Residual Probe:
Splits delta = cap_opt* - cap_frob into:
  - quantization loss:  cap_frob_unquant - cap_frob
  - objective gain:     cap_opt* - cap_frob_unquant
where:
  cap_frob         = 1 - ||(W_1 - A) L||_F^2 / ||A L||_F^2       (quantized Frobenius-fit W_1)
  cap_frob_unquant = 1 - ||(W_1_frob - A) L||_F^2 / ||A L||_F^2  (truncated SVD of A)
  cap_opt*         = sum(sv(A L)[:r]^2) / ||A L||_F^2            (closed-form Z-optimal rank-r)
Runs at ridge_frac in [1e-3, 1e-2, 1e-1].
Marks k_proj/v_proj at rank 128 as vacuous (rank >= min(d_out, d_in)).
"""
import json, math, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weft.converter import factorize_linear_layer
from weft.dataset_loader import download_wikitext2

GROUPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RIDGE_FRACS = [1e-3, 1e-2, 1e-1]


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_name)
    text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids = tok(text, return_tensors="pt").input_ids[0][: max_windows * seqlen]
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
        for g in GROUPS:
            parent = layer.self_attn if g in ["q_proj", "k_proj", "v_proj", "o_proj"] else layer.mlp
            mod = getattr(parent, g)
            hooks.append(mod.register_forward_hook(make_hook((li, g))))
            modules.append((li, g, mod))

    t0 = time.time()
    with torch.no_grad():
        for w in range(max_windows):
            model(ids[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device))
    for h in hooks:
        h.remove()
    print(f"[calib] Collected {max_windows * seqlen:,} tokens in {time.time() - t0:.1f}s")

    out = {"model": model_name, "calib_tokens": max_windows * seqlen, "ridge_fracs": RIDGE_FRACS, "results": {}}

    for rank in [64, 128]:
        out["results"][str(rank)] = {}
        # Precompute A, W1, W1_frob for each layer/group once
        cache = {}
        for li, g, mod in modules:
            W = mod.weight.data.float()
            wl = factorize_linear_layer(W, base_rank=rank, num_paths=2, itq_iterations=3, adaptive_rank=False)
            with torch.no_grad():
                W0 = rec_path(wl, 0, device)
                W1 = rec_path(wl, 1, device)
                A = W - W0
                r = min(rank, min(A.shape))
                U, S, Vh = torch.linalg.svd(A, full_matrices=False)
                W1_frob = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
                cache[(li, g)] = (A.cpu(), W1.cpu(), W1_frob.cpu(), r, min(A.shape))
            del wl

        for rf in RIDGE_FRACS:
            print(f"\n=== RANK {rank} | ridge_frac={rf:.0e} (mean across 24 layers) ===")
            print(f"{'group':10s} {'note':8s} {'cap_frob':>9s} {'cap_frob*':>9s} {'cap_opt*':>9s} {'q_loss':>8s} {'obj_gain':>9s} {'cond(Z)':>9s}")
            rows = []
            for g in GROUPS:
                cf_l, cfu_l, co_l, cz_l = [], [], [], []
                vacuous = False
                for li, gg, _ in modules:
                    if gg != g:
                        continue
                    A_c, W1_c, W1f_c, r, min_dim = cache[(li, g)]
                    if r >= min_dim:
                        vacuous = True
                    A = A_c.to(device)
                    W1 = W1_c.to(device)
                    W1_frob = W1f_c.to(device)
                    C = (cov[(li, g)] / counts[(li, g)]).to(device=device, dtype=torch.float32)
                    C = 0.5 * (C + C.t())
                    lam = rf * float(torch.diag(C).mean().item())
                    Z = C + lam * torch.eye(C.shape[0], device=device, dtype=torch.float32)
                    ev = torch.linalg.eigvalsh(Z)
                    cz_l.append((ev[-1] / ev[0].clamp_min(1e-30)).item())
                    L = torch.linalg.cholesky(Z)

                    AL = A @ L
                    e_tot = AL.pow(2).sum().item()
                    e_frob_rem = ((W1 - A) @ L).pow(2).sum().item()
                    e_fu_rem = ((W1_frob - A) @ L).pow(2).sum().item()
                    sv = torch.linalg.svdvals(AL)
                    e_opt_cap = sv[:r].pow(2).sum().item()

                    cf_l.append(1.0 - e_frob_rem / max(e_tot, 1e-30))
                    cfu_l.append(1.0 - e_fu_rem / max(e_tot, 1e-30))
                    co_l.append(e_opt_cap / max(e_tot, 1e-30))

                n = len(cf_l)
                cf = sum(cf_l) / n
                cfu = sum(cfu_l) / n
                co = sum(co_l) / n
                ql = cfu - cf
                og = co - cfu
                cz = sum(cz_l) / n
                note = "VACUOUS" if vacuous else ""
                print(f"{g:10s} {note:8s} {cf:9.4f} {cfu:9.4f} {co:9.4f} {ql:+8.4f} {og:+9.4f} {cz:9.1e}")
                rows.append({
                    "group": g, "vacuous": vacuous,
                    "cap_frob": cf, "cap_frob_unquant": cfu, "cap_opt_unquant": co,
                    "quant_loss": ql, "obj_gain": og, "cond_Z_mean": cz,
                })
            out["results"][str(rank)][f"{rf:.0e}"] = rows

    out_path = "results/e20_activation_3way_split_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
