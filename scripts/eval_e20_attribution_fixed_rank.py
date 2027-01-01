#!/usr/bin/env python3
"""
E20 Section 3.2 Attribution Test (Fixed-Rank Path Effect):
Start from rank-64 1-path (r64p1, adaptive_rank=False) and swap one module
group at a time to rank-64 2-path (r64p2, adaptive_rank=False).
This isolates the pure path effect at fixed rank 64 with no rank change bundled.
Runs all 7 groups (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
and reports delta NLL, % of total gap, and delta NLL per added Mbit.
"""
import json, math, os, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from weft.converter import factorize_linear_layer
from weft.dataset_loader import download_wikitext2

GROUPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@torch.no_grad()
def eval_ppl(model, input_ids: torch.Tensor, seqlen: int, device) -> dict:
    n_windows = input_ids.numel() // seqlen
    total_nll, total_tok = 0.0, 0
    for w in range(n_windows):
        x = input_ids[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(device)
        logits = model(x).logits.float()
        nll = nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum")
        total_nll += nll.item()
        total_tok += x.numel() - 1
    mean_nll = total_nll / total_tok
    return {"mean_nll": mean_nll, "ppl": math.exp(mean_nll), "predicted_tokens": total_tok}


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, max_windows, itq_iters = 512, 128, 3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_name)
    text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids = tok(text, return_tensors="pt").input_ids[0][: max_windows * seqlen]

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()
    fp16 = eval_ppl(model, ids, seqlen, device)
    print(f"[FP16] PPL={fp16['ppl']:.4f} NLL={fp16['mean_nll']:.6f}")

    modules = []
    for pname, parent in list(model.model.layers.named_modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and cname in GROUPS:
                modules.append((pname, cname, child))

    print(f"[prep] Found {len(modules)} linear modules across {len(GROUPS)} groups")
    cache_p1, cache_p2 = {}, {}
    group_stats = {g: {"count": 0, "params": 0, "bits_p1": 0.0, "bits_p2": 0.0} for g in GROUPS}

    t0 = time.time()
    for idx, (pname, cname, child) in enumerate(modules):
        W = child.weight.data.float()
        wl1 = factorize_linear_layer(W, base_rank=64, num_paths=1, itq_iterations=itq_iters, adaptive_rank=False)
        wl2 = factorize_linear_layer(W, base_rank=64, num_paths=2, itq_iterations=itq_iters, adaptive_rank=False)
        with torch.no_grad():
            cache_p1[idx] = wl1.reconstruct_weight().to(torch.float16).cpu()
            cache_p2[idx] = wl2.reconstruct_weight().to(torch.float16).cpu()
        n = W.numel()
        group_stats[cname]["count"] += 1
        group_stats[cname]["params"] += n
        group_stats[cname]["bits_p1"] += wl1.bits_per_weight() * n
        group_stats[cname]["bits_p2"] += wl2.bits_per_weight() * n
        del wl1, wl2
    print(f"[prep] Quantized all modules in {time.time() - t0:.1f}s")

    # Apply all r64p1 baseline
    with torch.no_grad():
        for idx, (_, _, child) in enumerate(modules):
            child.weight.data.copy_(cache_p1[idx].to(device))
    base = eval_ppl(model, ids, seqlen, device)
    print(f"[r64p1 base] PPL={base['ppl']:.4f} NLL={base['mean_nll']:.6f}")

    # Apply all r64p2 reference
    with torch.no_grad():
        for idx, (_, _, child) in enumerate(modules):
            child.weight.data.copy_(cache_p2[idx].to(device))
    full_p2 = eval_ppl(model, ids, seqlen, device)
    total_gap = full_p2["mean_nll"] - base["mean_nll"]
    print(f"[r64p2 full] PPL={full_p2['ppl']:.4f} NLL={full_p2['mean_nll']:.6f}  gap={total_gap:.6f} nats")

    # Restore r64p1, then swap one group at a time to r64p2
    with torch.no_grad():
        for idx, (_, _, child) in enumerate(modules):
            child.weight.data.copy_(cache_p1[idx].to(device))

    results = []
    for g in GROUPS:
        idxs = [i for i, (_, cname, _) in enumerate(modules) if cname == g]
        with torch.no_grad():
            for i in idxs:
                modules[i][2].weight.data.copy_(cache_p2[i].to(device))
        res = eval_ppl(model, ids, seqlen, device)
        with torch.no_grad():
            for i in idxs:
                modules[i][2].weight.data.copy_(cache_p1[i].to(device))

        dnll = res["mean_nll"] - base["mean_nll"]
        added_bits = group_stats[g]["bits_p2"] - group_stats[g]["bits_p1"]
        dnll_per_mbit = dnll / (added_bits / 1e6) if added_bits != 0 else 0.0
        share = (dnll / total_gap) if total_gap != 0 else 0.0
        row = {
            "group": g,
            "count": group_stats[g]["count"],
            "params": group_stats[g]["params"],
            "bits_r64p1": group_stats[g]["bits_p1"],
            "bits_r64p2": group_stats[g]["bits_p2"],
            "added_bits": added_bits,
            "ppl": res["ppl"],
            "mean_nll": res["mean_nll"],
            "delta_nll_vs_r64p1": dnll,
            "share_of_total_gap": share,
            "delta_nll_per_mbit": dnll_per_mbit,
        }
        results.append(row)
        print(f"[{g:9s}] PPL={res['ppl']:11.2f} dNLL={dnll:+.4f} ({share*100:5.1f}%) added_Mbits={added_bits/1e6:5.2f} dNLL/Mbit={dnll_per_mbit:+.4f}")

    out_path = "results/e20_attribution_fixed_rank_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "seqlen": seqlen,
            "max_windows": max_windows,
            "adaptive_rank": False,
            "base_rank": 64,
            "fp16": fp16,
            "r64p1_base": base,
            "r64p2_full": full_p2,
            "total_gap_nats": total_gap,
            "groups": results,
        }, f, indent=2)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
