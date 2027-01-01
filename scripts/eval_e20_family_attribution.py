#!/usr/bin/env python3
"""
E20 3-Family Fixed-Rank Path Attribution:
Swaps whole families (score, value, mlp) from 1-path to 2-path at fixed rank 64
and fixed rank 128 (adaptive_rank=False, 128 WikiText-2 windows, seqlen=512).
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


def run_rank(model, orig_weights, modules, ids, seqlen, device, base_rank, itq_iters=3):
    print(f"\n=== RANK {base_rank} ===")
    cache_p1, cache_p2 = {}, {}
    fam_stats = {f: {"params": 0, "bits_p1": 0.0, "bits_p2": 0.0} for f in FAMILIES}
    name_to_fam = {g: f for f, gs in FAMILIES.items() for g in gs}

    t0 = time.time()
    for i, (_, cname, child) in enumerate(modules):
        W = orig_weights[i].to(device).float()
        wl1 = factorize_linear_layer(W, base_rank=base_rank, num_paths=1, itq_iterations=itq_iters, adaptive_rank=False)
        wl2 = factorize_linear_layer(W, base_rank=base_rank, num_paths=2, itq_iterations=itq_iters, adaptive_rank=False)
        with torch.no_grad():
            cache_p1[i] = wl1.reconstruct_weight().to(torch.float16).cpu()
            cache_p2[i] = wl2.reconstruct_weight().to(torch.float16).cpu()
        f = name_to_fam[cname]
        n = W.numel()
        fam_stats[f]["params"] += n
        fam_stats[f]["bits_p1"] += wl1.bits_per_weight() * n
        fam_stats[f]["bits_p2"] += wl2.bits_per_weight() * n
        del wl1, wl2
    print(f"[rank {base_rank}] Quantized in {time.time() - t0:.1f}s")

    # All 1p baseline
    with torch.no_grad():
        for i, (_, _, child) in enumerate(modules):
            child.weight.data.copy_(cache_p1[i].to(device))
    base = eval_ppl(model, ids, seqlen, device)
    print(f"[rank {base_rank} all-1p] PPL={base['ppl']:11.2f} NLL={base['mean_nll']:.6f}")

    # All 2p reference
    with torch.no_grad():
        for i, (_, _, child) in enumerate(modules):
            child.weight.data.copy_(cache_p2[i].to(device))
    full = eval_ppl(model, ids, seqlen, device)
    gap = full["mean_nll"] - base["mean_nll"]
    print(f"[rank {base_rank} all-2p] PPL={full['ppl']:11.2f} NLL={full['mean_nll']:.6f}  gap={gap:+.6f} nats")

    # Restore all-1p, swap one family at a time
    with torch.no_grad():
        for i, (_, _, child) in enumerate(modules):
            child.weight.data.copy_(cache_p1[i].to(device))

    fam_results = []
    sum_dnll = 0.0
    for f, gs in FAMILIES.items():
        idxs = [i for i, (_, cname, _) in enumerate(modules) if cname in gs]
        with torch.no_grad():
            for i in idxs:
                modules[i][2].weight.data.copy_(cache_p2[i].to(device))
        res = eval_ppl(model, ids, seqlen, device)
        with torch.no_grad():
            for i in idxs:
                modules[i][2].weight.data.copy_(cache_p1[i].to(device))

        dnll = res["mean_nll"] - base["mean_nll"]
        sum_dnll += dnll
        added_bits = fam_stats[f]["bits_p2"] - fam_stats[f]["bits_p1"]
        share = (dnll / gap) if gap != 0 else 0.0
        dnll_per_mbit = dnll / (added_bits / 1e6) if added_bits != 0 else 0.0
        fam_results.append({
            "family": f,
            "groups": gs,
            "params": fam_stats[f]["params"],
            "added_bits": added_bits,
            "ppl": res["ppl"],
            "mean_nll": res["mean_nll"],
            "delta_nll": dnll,
            "share_of_gap": share,
            "delta_nll_per_mbit": dnll_per_mbit,
        })
        print(f"[{f:6s}] PPL={res['ppl']:11.2f} dNLL={dnll:+.4f} ({share*100:5.1f}%) added_Mbits={added_bits/1e6:5.2f} dNLL/Mbit={dnll_per_mbit:+.4f}")

    print(f"[sum   ] dNLL={sum_dnll:+.4f} ({(sum_dnll/gap)*100:5.1f}% of joint gap {gap:+.4f})")
    return {
        "base_rank": base_rank,
        "all_1p": base,
        "all_2p": full,
        "total_gap_nats": gap,
        "sum_family_dnll": sum_dnll,
        "sum_share_of_gap": sum_dnll / gap if gap != 0 else 0.0,
        "families": fam_results,
    }


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    seqlen, max_windows = 512, 128
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_name)
    text = open(download_wikitext2("test"), encoding="utf-8").read()
    ids = tok(text, return_tensors="pt").input_ids[0][: max_windows * seqlen]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()

    modules = []
    for pname, parent in list(model.model.layers.named_modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and cname in ALL_GROUPS:
                modules.append((pname, cname, child))
    orig_weights = {i: child.weight.data.cpu().clone() for i, (_, _, child) in enumerate(modules)}

    r64 = run_rank(model, orig_weights, modules, ids, seqlen, device, base_rank=64)
    r128 = run_rank(model, orig_weights, modules, ids, seqlen, device, base_rank=128)

    out_path = "results/e20_family_attribution_2027-01-01.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": model_name,
            "seqlen": seqlen,
            "max_windows": max_windows,
            "adaptive_rank": False,
            "rank_64": r64,
            "rank_128": r128,
        }, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
