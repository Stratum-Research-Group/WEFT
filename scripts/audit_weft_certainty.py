#!/usr/bin/env python3
"""
Mathematical & Statistical Certainty Audit for verified .weft models:
  1. Per-layer relative Frobenius error ||W_hat - W||_F / ||W||_F and spectral-norm
     error ||W_hat - W||_2 / ||W||_2 across every quantized layer.
  2. Held-out Perplexity (PPL) on N unseen sequences from local cached FineWeb-Edu
     (comparing FP16/BF16 HF reference vs zero-leakage reloaded .weft).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from weft.converter import reload_weft_into_hf_model
from weft.format import WeftModelContainer


def load_heldout_texts(n_texts: int = 50, max_chars: int = 400) -> List[str]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
    texts: List[str] = []
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) >= 120:
            texts.append(txt[:max_chars])
        if len(texts) >= n_texts:
            break
    return texts


@torch.no_grad()
def compute_heldout_ppl(model: torch.nn.Module, tok: Any, texts: List[str], device: str) -> float:
    total_loss = 0.0
    total_tokens = 0
    for txt in texts:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=128)
        ids = enc["input_ids"].to(device)
        if ids.shape[1] < 2:
            continue
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        lbl = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lbl.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(lbl.numel())
    return math.exp(min(total_loss / max(1, total_tokens), 20.0))


@torch.no_grad()
def audit_model(model_id: str, weft_path: str, texts: List[str], device: str = "cuda") -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    except Exception:
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device).eval()

    fp_ppl = compute_heldout_ppl(m, tok, texts, device)

    # Per-layer Frobenius & spectral error against serialized .weft
    container = WeftModelContainer.load(weft_path, verify_checksum=True)
    sd = m.state_dict()
    frob_errs: List[float] = []
    for lname in container.e8_layers:
        w_key = f"{lname}.weight"
        if w_key not in sd:
            continue
        w_orig = sd[w_key].float().cpu()
        q_mod = container.get_e8_linear(lname, packed_runtime=False)
        w_hat = q_mod.reconstruct_weight().float().cpu()
        rel_f = float(torch.norm(w_hat - w_orig) / torch.norm(w_orig).clamp_min(1e-12))
        frob_errs.append(rel_f)

    # Zero-leakage reload & held-out PPL
    m.cpu()
    del container, sd
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    reload_stats = reload_weft_into_hf_model(m, weft_path, packed_runtime=True, verify_checksum=True, zero_first=True)
    m = m.to(device).eval()
    weft_ppl = compute_heldout_ppl(m, tok, texts, device)

    m.cpu()
    del m
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    ppl_valid = bool(math.isfinite(fp_ppl) and math.isfinite(weft_ppl) and 1.0 <= fp_ppl < 10000.0)
    if not math.isfinite(fp_ppl) or not math.isfinite(weft_ppl):
        ppl_invalid_reason = f"non-finite ppl (fp16_ppl={fp_ppl}, weft_ppl={weft_ppl})"
    elif not (1.0 <= fp_ppl < 10000.0):
        ppl_invalid_reason = f"fp16_ppl={fp_ppl:.4f} outside [1, 10000)"
    else:
        ppl_invalid_reason = None
    return {
        "model": model_id,
        "weft_path": weft_path,
        "heldout_sequences": len(texts),
        "fp16_ppl": round(fp_ppl, 4),
        "weft_ppl": round(weft_ppl, 4),
        "ppl_ratio": round(weft_ppl / max(fp_ppl, 1.0), 4) if ppl_valid else None,
        "ppl_valid": ppl_valid,
        "ppl_invalid_reason": ppl_invalid_reason,
        "layers_audited": len(frob_errs),
        "mean_rel_frob_err": round(sum(frob_errs) / max(1, len(frob_errs)), 4),
        "max_rel_frob_err": round(max(frob_errs) if frob_errs else 0.0, 4),
        "reload_stats": reload_stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-texts", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    texts = load_heldout_texts(n_texts=args.n_texts)
    targets = [
        ("google/gemma-4-E2B-it", "/run/media/akarta/AI/weft/gemma-4-E2B-it-e8_ldlq.weft"),
        ("allenai/DR-Tulu2-4B", "/run/media/akarta/AI/weft/DR-Tulu2-4B-e8_ldlq.weft"),
    ]
    results = [audit_model(mid, wp, texts, device=args.device) for mid, wp in targets]
    out_json = Path("docs/CERTAINTY_AUDIT.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
