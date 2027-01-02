#!/usr/bin/env python3
"""
E20 Two-Sided SwiGLU Weighted SVD PPL Test:
Invocation:
  .venv/bin/python scripts/eval_e20_mlp_twosided_ppl.py

For SwiGLU MLP: out = (up(x)) * silu(gate(x)).
  - up_proj residual A is weighted on the output side by d_up = RMS(silu(gate(x)))
  - gate_proj residual A is weighted on the output side by d_gate = RMS(up(x))
  - down_proj keeps one-sided input covariance weight L (unchanged)
Closed-form: M = D @ A @ L -> truncated rank-r SVD M_r -> W_1* = D^{-1} M_r L^{-1}.
Quantizes W_1* with the exact same 1-path quantizer and evaluates the mlp arm
against all-frob at ranks 64 and 128 (adaptive_rank=False, 128 WikiText-2 windows).
"""
import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from weft.converter import factorize_linear_layer
from weft.dataset_loader import download_wikitext2

ALL_GROUPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MLP_GROUPS = ["gate_proj", "up_proj", "down_proj"]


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

    cov, counts = {}, {}
    out_sq = {}  # (li, "up_d" | "gate_d") -> sum of squared output weights
    hooks, modules = [], []

    def make_hook(li, g):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            c = x.t() @ x
            key = (li, g)
            if key not in cov:
                cov[key] = c.cpu()
                counts[key] = x.shape[0]
            else:
                cov[key] += c.cpu()
                counts[key] += x.shape[0]
            if g == "gate_proj":
                y = F.silu(out.detach().float()).reshape(-1, out.shape[-1])
                s = y.pow(2).sum(dim=0).cpu()
                out_sq[(li, "up_d")] = out_sq.get((li, "up_d"), 0.0) + s
            elif g == "up_proj":
                y = out.detach().float().reshape(-1, out.shape[-1])
                s = y.pow(2).sum(dim=0).cpu()
                out_sq[(li, "gate_d")] = out_sq.get((li, "gate_d"), 0.0) + s
        return hook

    for li, layer in enumerate(model.model.layers):
        for g in ALL_GROUPS:
            parent = layer.self_attn if g in ["q_proj", "k_proj", "v_proj", "o_proj"] else layer.mlp
            mod = getattr(parent, g)
            hooks.append(mod.register_forward_hook(make_hook(li, g)))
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
        "command": ".venv/bin/python scripts/eval_e20_mlp_twosided_ppl.py",
        "seqlen": seqlen,
        "eval_windows": eval_windows,
        "calib_tokens": calib_windows * seqlen,
        "ridge_frac": ridge_frac,
        "adaptive_rank": False,
        "ranks": {},
    }

    for rank in [64, 128]:
        print(f"\n=== RANK {rank} (MLP two-sided SwiGLU Z-opt vs all-frob) ===")
        cache_frob, cache_2s = {}, {}
        t0 = time.time()
        for i, (li, g, mod) in enumerate(modules):
            W = orig_weights[i].to(device).float()
            wl = factorize_linear_layer(W, base_rank=rank, num_paths=2, itq_iterations=3, adaptive_rank=False)
            with torch.no_grad():
                W0 = rec_path(wl, 0, device)
                W1 = rec_path(wl, 1, device)
                cache_frob[i] = (W0 + W1).to(torch.float16).cpu()
                if g not in MLP_GROUPS:
                    cache_2s[i] = cache_frob[i]
                    del wl
                    continue

                C = (cov[(li, g)] / counts[(li, g)]).to(device=device, dtype=torch.float32)
                C = 0.5 * (C + C.t())
                lam = ridge_frac * float(torch.diag(C).mean().item())
                Z = C + lam * torch.eye(C.shape[0], device=device, dtype=torch.float32)
                L = torch.linalg.cholesky(Z)

                A = W - W0
                r = min(rank, min(A.shape))

                if g == "up_proj":
                    d = torch.sqrt(out_sq[(li, "up_d")] / counts[(li, "gate_proj")]).to(device)
                    d = d.clamp_min(1e-3 * float(d.mean().item()))
                elif g == "gate_proj":
                    d = torch.sqrt(out_sq[(li, "gate_d")] / counts[(li, "up_proj")]).to(device)
                    d = d.clamp_min(1e-3 * float(d.mean().item()))
                else:  # down_proj: one-sided
                    d = torch.ones(A.shape[0], device=device, dtype=torch.float32)

                M = (d.unsqueeze(1) * A) @ L
                U, S, Vh = torch.linalg.svd(M, full_matrices=False)
                M_r = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
                W1_opt = torch.linalg.solve_triangular(L.t(), M_r.t(), upper=True).t() / d.unsqueeze(1)
            del wl

            wl_opt = factorize_linear_layer(W1_opt, base_rank=rank, num_paths=1, itq_iterations=3, adaptive_rank=False)
            with torch.no_grad():
                W1_opt_q = wl_opt.reconstruct_weight().to(device=device, dtype=torch.float32)
                cache_2s[i] = (W0 + W1_opt_q).to(torch.float16).cpu()
            del wl_opt
        print(f"[rank {rank}] Built caches in {time.time() - t0:.1f}s")

        # All Frobenius baseline
        with torch.no_grad():
            for i, (_, _, mod) in enumerate(modules):
                mod.weight.data.copy_(cache_frob[i].to(device))
        base = eval_ppl(model, ids_eval, seqlen, device)
        print(f"[all-frob    ] PPL={base['ppl']:11.2f} NLL={base['mean_nll']:.6f}")

        # Swap MLP (gate, up, down) to two-sided Z-opt
        with torch.no_grad():
            for i, (_, g, mod) in enumerate(modules):
                if g in MLP_GROUPS:
                    mod.weight.data.copy_(cache_2s[i].to(device))
        res_all = eval_ppl(model, ids_eval, seqlen, device)
        print(f"[mlp 2s all  ] PPL={res_all['ppl']:11.2f} NLL={res_all['mean_nll']:.6f}  dNLL={res_all['mean_nll']-base['mean_nll']:+.4f}")

        # Also swap gate+up only (leaving down_proj frob)
        with torch.no_grad():
            for i, (_, g, mod) in enumerate(modules):
                if g == "down_proj":
                    mod.weight.data.copy_(cache_frob[i].to(device))
        res_gu = eval_ppl(model, ids_eval, seqlen, device)
        print(f"[gate+up 2s  ] PPL={res_gu['ppl']:11.2f} NLL={res_gu['mean_nll']:.6f}  dNLL={res_gu['mean_nll']-base['mean_nll']:+.4f}")

        out["ranks"][str(rank)] = {
            "all_frob": base,
            "mlp_twosided": {**res_all, "delta_nll_vs_frob": res_all["mean_nll"] - base["mean_nll"]},
            "gate_up_twosided": {**res_gu, "delta_nll_vs_frob": res_gu["mean_nll"] - base["mean_nll"]},
        }

    out_path = "results/e20_mlp_twosided_ppl_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
