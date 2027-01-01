#!/usr/bin/env python3
"""
E20 Quantized Z-Optimal vs Quantized Frobenius Comparison:
For each linear layer in Qwen2.5-0.5B-Instruct (ranks 64 and 128, ridge_frac=1e-2):
  A = W - W_0  (residual left by path 0)
  Z = C + lambda * I = L L^T
  W_1* = closed-form Z-optimal rank-r approximation of A
  W_1*_q = factorize_linear_layer(W_1*, base_rank=r, num_paths=1, itq_iterations=3, adaptive_rank=False)

Compares in the Z metric:
  - cap_frob      (quantized Frobenius-fit W_1)
  - cap_opt_quant (quantized Z-optimal W_1*_q)
  - cap_opt*      (unquantized Z-optimal upper bound)
"""
import json, math, os, time
import torch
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
    seqlen, max_windows, ridge_frac = 512, 16, 1e-2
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

    out = {"model": model_name, "calib_tokens": max_windows * seqlen, "ridge_frac": ridge_frac, "ranks": {}}
    for rank in [64, 128]:
        print(f"\n=== RANK {rank} | ridge_frac={ridge_frac:.0e} (mean across 24 layers) ===")
        print(f"{'group':10s} {'note':8s} {'cap_frob':>9s} {'cap_opt_q':>10s} {'delta_q':>9s} {'cap_opt*':>9s} {'q_ret':>7s}")
        rows = []
        for g in GROUPS:
            cf_l, coq_l, co_l = [], [], []
            vacuous = False
            for li, gg, mod in modules:
                if gg != g:
                    continue
                W = mod.weight.data.float()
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
                    if r >= min(A.shape):
                        vacuous = True

                    # Closed-form Z-optimal rank-r W_1*:
                    # AL = U S V^T  ->  W_1* = (U_r S_r V_r^T) L^{-1}
                    AL = A @ L
                    e_tot = AL.pow(2).sum().item()
                    U, S, Vh = torch.linalg.svd(AL, full_matrices=False)
                    e_opt_cap = S[:r].pow(2).sum().item()
                    AL_r = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
                    # Solve W1_opt @ L = AL_r  =>  L^T @ W1_opt^T = AL_r^T
                    W1_opt = torch.linalg.solve_triangular(L.t(), AL_r.t(), upper=True).t()

                del wl

                # Quantize W1_opt with the exact same 1-path quantizer
                wl_opt = factorize_linear_layer(W1_opt, base_rank=rank, num_paths=1, itq_iterations=3, adaptive_rank=False)
                with torch.no_grad():
                    W1_opt_q = wl_opt.reconstruct_weight().to(device=device, dtype=torch.float32)
                    e_frob_rem = ((W1 - A) @ L).pow(2).sum().item()
                    e_oq_rem = ((W1_opt_q - A) @ L).pow(2).sum().item()
                    cf_l.append(1.0 - e_frob_rem / max(e_tot, 1e-30))
                    coq_l.append(1.0 - e_oq_rem / max(e_tot, 1e-30))
                    co_l.append(e_opt_cap / max(e_tot, 1e-30))
                del wl_opt

            n = len(cf_l)
            cf = sum(cf_l) / n
            coq = sum(coq_l) / n
            co = sum(co_l) / n
            dq = coq - cf
            ret = (coq / co) if co > 0 else 0.0
            note = "VACUOUS" if vacuous else ""
            print(f"{g:10s} {note:8s} {cf:9.4f} {coq:10.4f} {dq:+9.4f} {co:9.4f} {ret:7.3f}")
            rows.append({
                "group": g, "vacuous": vacuous,
                "cap_frob": cf, "cap_opt_quant": coq, "delta_quant": dq,
                "cap_opt_unquant": co, "quant_retention": ret,
            })
        out["ranks"][str(rank)] = rows

    out_path = "results/e20_activation_quantized_compare_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
