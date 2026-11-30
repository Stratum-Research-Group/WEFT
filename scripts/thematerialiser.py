#!/usr/bin/env python3
"""
scripts/thematerialiser.py  (rewritten)
The Materialiser: reads a real .weft container, reconstructs every factorized layer
    W_hat = sum_p diag(h_p) @ (U_b,p @ diag(l_p) @ V_b,p^T) @ diag(g_p)
(via WeftSubBitLinear.reconstruct_weight), and writes a loadable dense safetensors
model with the real config. Every number it prints is measured from the data.

What a .weft file does and does not hold (FIX 13 in weft/converter.py skips them):
  held:     every 2D linear weight except embeddings / lm_head, plus their biases
  not held: embed_tokens, lm_head, RMSNorm weights, tokenizer
Those come from --base-model (the original model dir). Without it the output would not
be a complete model, so the script refuses to write one.

With --base-model it also measures, per layer, the error against the original weights:
relative Frobenius error, cosine similarity, SNR, PSNR, and an estimated spectral norm
of (W - W_hat) by power iteration. These are measurements, not certificates. Nothing
here is a Lean verification and the script does not claim one.

Usage:
  python scripts/thematerialiser.py model.weft --base-model /path/to/orig --output out_dir
  python scripts/thematerialiser.py model.weft --dry-run          (reads + plans, writes nothing)
  add --eval to compare perplexity and 6 fixed greedy prompts, original vs materialised

Stratum Research Group - Apache-2.0
"""

import os
import sys
import json
import time
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional

# make `weft` importable when run from scripts/ or elsewhere
_REPO = Path(__file__).resolve().parent.parent
for _p in (_REPO, Path.cwd()):
    if (_p / "weft" / "format.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
from weft.format import WeftModelContainer


def format_bytes(sz: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if sz < 1024.0:
            return f"{sz:3.2f} {unit}"
        sz /= 1024.0
    return f"{sz:.2f} PB"


def find_weft(source: Path) -> List[Path]:
    if source.is_file():
        return [source]
    return sorted(source.glob("*.weft"))


def spectral_norm_estimate(E: torch.Tensor, iters: int = 30) -> float:
    """Power iteration estimate of ||E||_2 (a lower bound that converges from below)."""
    v = torch.randn(E.shape[1], dtype=torch.float32)
    v /= v.norm()
    s = 0.0
    for _ in range(iters):
        u = E @ v
        un = u.norm()
        if un == 0:
            return 0.0
        u /= un
        v = E.t() @ u
        s = float(v.norm())
        if s == 0:
            return 0.0
        v /= v.norm()
    return s


def layer_metrics(W: torch.Tensor, What: torch.Tensor) -> Dict[str, float]:
    W = W.float()
    What = What.float()
    E = W - What
    wn2 = float((W * W).sum())
    en2 = float((E * E).sum())
    dot = float((W * What).sum())
    hn = float(What.norm())
    mse = en2 / W.numel()
    peak2 = float(W.abs().max()) ** 2
    tiny = 1e-30
    return {
        "rel_frobenius": (en2 ** 0.5) / max(wn2 ** 0.5, tiny),
        "cosine": dot / max((wn2 ** 0.5) * hn, tiny),
        "snr_db": 10.0 * __import__("math").log10(max(wn2, tiny) / max(en2, tiny)),
        "psnr_db": 10.0 * __import__("math").log10(max(peak2, tiny) / max(mse, tiny)),
        "spectral_norm_err_est": spectral_norm_estimate(E),
        "spectral_norm_ref_est": spectral_norm_estimate(W),
    }


def materialise_model(source: Path, output_dir: Path, base_model: Optional[Path],
                      precision: str = "auto", dry_run: bool = False,
                      do_eval: bool = False) -> int:
    print("=" * 80)
    print("  THE MATERIALISER")
    print(f"  Source .weft : {source.resolve()}")
    print(f"  Base model   : {base_model.resolve() if base_model else '(none)'}")
    print(f"  Output       : {output_dir.resolve()}")
    print("=" * 80)

    shards = find_weft(source)
    if not shards:
        print(f"[ERROR] No .weft file found at {source}")
        return 2
    if len(shards) > 1:
        print(f"[ERROR] {len(shards)} .weft files found; pass one file explicitly "
              f"(multi-shard containers are not supported by weft.format.load).")
        return 2
    weft_path = shards[0]
    weft_bytes = weft_path.stat().st_size

    t0 = time.time()
    container = WeftModelContainer.load(str(weft_path))   # real parse of header, table, payload
    config = dict(container.metadata)
    names = list(container.tensors.keys())
    n_params = sum(t["in_features"] * t["out_features"] for t in container.tensors.values())
    print(f"\n[CONTAINER] read {len(names)} factorized layers, {n_params/1e6:.1f}M weights, "
          f"{format_bytes(weft_bytes)} on disk")
    print(f"[CONTAINER] effective bits/weight over factorized layers (file size / weights): "
          f"{weft_bytes * 8 / n_params:.4f}")
    if "model_type" not in config:
        print("[ERROR] container metadata holds no model config (no model_type); cannot write a real config.")
        return 2
    print(f"[CONFIG]    model_type={config.get('model_type')} hidden={config.get('hidden_size')} "
          f"layers={config.get('num_hidden_layers')} vocab={config.get('vocab_size')}")

    # Non-factorized tensors must come from the base model
    base_tensors = None
    if base_model is not None:
        from safetensors import safe_open
        bfiles = sorted(base_model.glob("*.safetensors"))
        if not bfiles:
            print(f"[ERROR] no .safetensors in base model dir {base_model}")
            return 2
        base_tensors = {}
        for bf in bfiles:
            h = safe_open(str(bf), "pt")
            for k in h.keys():
                base_tensors[k] = (h, k)
        factor_keys = set()
        for n in names:
            factor_keys.add(n + ".weight")
            if container.tensors[n]["bias"] is not None:
                factor_keys.add(n + ".bias")
        carried = [k for k in base_tensors if k not in factor_keys]
        missing_in_base = [n for n in names if n + ".weight" not in base_tensors]
        if missing_in_base:
            print(f"[ERROR] {len(missing_in_base)} container layers not found in base model, e.g. {missing_in_base[:3]}")
            return 2
        print(f"[BASE]      {len(carried)} tensors carried over unchanged from base model "
              f"(embeddings / norms / head, not stored in .weft)")
        if precision == "auto":
            dt0 = next(iter(base_tensors.values()))
            precision = {"torch.bfloat16": "bf16", "torch.float16": "fp16",
                         "torch.float32": "fp32"}[str(dt0[0].get_tensor(dt0[1]).dtype)]
    else:
        carried = []
        if precision == "auto":
            precision = "fp16"
        print("[WARN] no --base-model: embeddings, norms and lm_head are not in the .weft, so a complete "
              "loadable model and error-vs-original metrics are not possible.")
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    print(f"[PRECISION] {precision}")

    if dry_run or base_tensors is None:
        orig_bytes = n_params * 2
        print(f"\n[PLAN] would write {len(names)} reconstructed layers"
              f" (~{format_bytes(n_params * dt.itemsize)} for them).")
        if base_tensors is None:
            print("[STOP] refusing to write a partial model without --base-model.")
            return 0 if dry_run else 2
        print("[DRY RUN] nothing written.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    out_tensors: Dict[str, torch.Tensor] = {}
    per_layer = {}
    print("\n[RECONSTRUCTING]")
    for i, name in enumerate(names, 1):
        layer = container.get_subbit_linear(name)
        with torch.no_grad():
            What = layer.reconstruct_weight()                  # fp32 (d_out, d_in)
        What_out = What.to(dt)
        out_tensors[name + ".weight"] = What_out
        if layer.bias is not None:
            out_tensors[name + ".bias"] = layer.bias.detach().to(dt)
        h, k = base_tensors[name + ".weight"]
        per_layer[name] = layer_metrics(h.get_tensor(k), What_out)
        per_layer[name]["rank"] = layer.rank
        per_layer[name]["bits_per_weight"] = layer.bits_per_weight()
        if i % 20 == 0 or i == len(names):
            print(f"  {i}/{len(names)} layers done")
    for k in carried:
        h, kk = base_tensors[k]
        out_tensors[k] = h.get_tensor(kk).to(dt) if h.get_tensor(kk).is_floating_point() else h.get_tensor(kk)

    # tied embeddings: lm_head is absent from the file when tie_word_embeddings is true; keep that
    from safetensors.torch import save_file
    out_file = output_dir / "model.safetensors"
    save_file({k: v.contiguous() for k, v in out_tensors.items()}, str(out_file),
              metadata={"format": "pt", "producer": "WEFT thematerialiser (reads .weft, reconstructs weights)"})
    final_bytes = out_file.stat().st_size

    # real config from the container metadata; tokenizer/generation files from base model
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    for aux in ["generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                "merges.txt", "special_tokens_map.json", "added_tokens.json"]:
        if (base_model / aux).exists():
            shutil.copy(base_model / aux, output_dir / aux)

    # aggregate measured metrics
    import statistics as st
    def col(key): return [m[key] for m in per_layer.values()]
    tot_w = sum(container.tensors[n]["in_features"] * container.tensors[n]["out_features"] for n in names)
    summary = {
        "source_weft": str(weft_path), "weft_bytes": weft_bytes,
        "effective_bits_per_weight_from_file": weft_bytes * 8 / n_params,
        "output_file": str(out_file), "output_bytes": final_bytes, "precision": precision,
        "layers": len(names), "weights_in_factorized_layers": tot_w,
        "elapsed_seconds": round(time.time() - t0, 2),
        "mean_rel_frobenius": st.mean(col("rel_frobenius")),
        "max_rel_frobenius": max(col("rel_frobenius")),
        "mean_cosine": st.mean(col("cosine")),
        "min_cosine": min(col("cosine")),
        "mean_snr_db": st.mean(col("snr_db")),
        "min_snr_db": min(col("snr_db")),
        "mean_psnr_db": st.mean(col("psnr_db")),
        "max_spectral_norm_err_est": max(col("spectral_norm_err_est")),
        "note": "All values measured against the original weights in --base-model. "
                "Spectral norms are power-iteration estimates. No formal certification is made.",
    }
    report = {"summary": summary, "per_layer": per_layer}
    with open(output_dir / "reconstruction_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 80)
    print("  MATERIALISATION DONE")
    print(f"  Output file         : {out_file.name} ({format_bytes(final_bytes)})")
    print(f"  Mean cosine         : {summary['mean_cosine']:.4f}   (min {summary['min_cosine']:.4f})")
    print(f"  Mean rel. Frobenius : {summary['mean_rel_frobenius']:.4f}   (max {summary['max_rel_frobenius']:.4f})")
    print(f"  Mean SNR            : {summary['mean_snr_db']:.2f} dB   (min {summary['min_snr_db']:.2f} dB)")
    print(f"  Max est. ||W-W^||_2 : {summary['max_spectral_norm_err_est']:.4f}")
    print(f"  Report              : reconstruction_report.json")
    print("=" * 80)

    if do_eval:
        run_eval(base_model, output_dir, output_dir / "eval_report.json")
    return 0


EVAL_TEXT = (
    "The city of Cape Town sits at the foot of Table Mountain on the south western tip of Africa. "
    "Ships have stopped there for centuries to rest and trade, and the harbour grew into a busy port. "
    "Today the city is known for its beaches, vineyards and a mild climate with wet winters. "
    "Scientists study the surrounding fynbos because it holds thousands of plant species found nowhere else. "
    "A model that has been compressed should still predict ordinary English text about as well as the original."
)
EVAL_PROMPTS = [
    "What is the capital of France?",
    "What is the chemical symbol for gold?",
    "What is 2 + 2?",
    "Which star is at the centre of our solar system?",
    "Which gas do humans need to breathe?",
    "What is the largest planet in the solar system?",
]


def _eval_one(model_dir, label):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16)
    model.eval()
    ids = tok(EVAL_TEXT, return_tensors="pt").input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss.item()
    answers = []
    for p in EVAL_PROMPTS:
        msgs = [{"role": "user", "content": p}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=24, do_sample=False)
        answers.append(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    del model
    print(f"[EVAL {label}] tokens={ids.shape[1]} PPL={torch.tensor(loss).exp().item():.2f}")
    for p, a in zip(EVAL_PROMPTS, answers):
        print(f"    {p} -> {a[:80]!r}")
    return {"ppl": float(torch.tensor(loss).exp()), "tokens": int(ids.shape[1]), "answers": dict(zip(EVAL_PROMPTS, answers))}


def run_eval(base_model: Path, out_dir: Path, report_path: Path):
    res = {"original": _eval_one(base_model, "original"), "materialised": _eval_one(out_dir, "materialised")}
    with open(report_path, "w") as f:
        json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="The Materialiser: rebuild a dense model from a .weft container")
    ap.add_argument("source", help=".weft file (or a directory holding exactly one)")
    ap.add_argument("--base-model", default=None,
                    help="original model dir: supplies embeddings/norms/head, tokenizer, and the weights to measure against")
    ap.add_argument("--output", default="build/materialised_models")
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval", action="store_true", help="compare PPL + 6 fixed prompts, original vs materialised")
    a = ap.parse_args()
    src = Path(a.source)
    sys.exit(materialise_model(src, Path(a.output), Path(a.base_model) if a.base_model else None,
                               a.precision, a.dry_run, a.eval))


if __name__ == "__main__":
    main()
