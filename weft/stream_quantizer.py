"""
Streaming Sharded Quantization Engine for Extreme 70B+ Foundation Models.
Downloads model shards one-by-one, decomposes linear weights into sub-bit .weft bitboards,
and deletes each raw uncompressed shard immediately to bound peak disk consumption.
"""

import os
import gc
import json
import time
import argparse
import torch
from huggingface_hub import hf_hub_download, HfApi
from safetensors import safe_open

from weft.converter import factorize_linear_layer, is_dense_tensor, check_reconstruction_norm
from weft.format import WeftModelContainer


def stream_quantize_hf_repo(
    repo_id: str,
    output_dir: str,
    base_rank: int = 64,
    itq_iterations: int = 10,
    max_shards: int = None
):
    """
    Streams shards from Hugging Face, quantizes them to sub-bit .weft,
    and removes raw safetensors to preserve disk capacity.
    """
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    
    # Identify safetensors shards
    shards = sorted([s.rfilename for s in info.siblings if s.rfilename.endswith('.safetensors') and 'model-' in s.rfilename])
    if not shards:
        # Check single safetensors
        shards = [s.rfilename for s in info.siblings if s.rfilename.endswith('.safetensors')]
        
    print(f"============================================================")
    print(f" Streaming Quantization Pipeline: {repo_id}")
    print(f" Total Shards: {len(shards)} | Target Output: {output_dir}")
    print(f"============================================================")
    
    os.makedirs(output_dir, exist_ok=True)
    temp_download_dir = os.path.join(output_dir, ".stream_staging")
    os.makedirs(temp_download_dir, exist_ok=True)
    
    if max_shards:
        shards = shards[:max_shards]
        print(f"Limiting execution to first {max_shards} shards.")

    total_t0 = time.time()
    
    for idx, shard_name in enumerate(shards):
        weft_shard_path = os.path.join(output_dir, f"{os.path.splitext(shard_name)[0]}_subbit.weft")
        if os.path.exists(weft_shard_path):
            print(f"\n>>> [Shard {idx+1}/{len(shards)}] Skipping {shard_name} (Already quantized: {weft_shard_path})")
            continue

        print(f"\n>>> [Shard {idx+1}/{len(shards)}] Downloading {shard_name}...")
        t_dl = time.time()
        shard_path = hf_hub_download(
            repo_id=repo_id,
            filename=shard_name,
            local_dir=temp_download_dir,
            local_dir_use_symlinks=False
        )
        dl_size_mb = os.path.getsize(shard_path) / 1e6
        print(f"Downloaded {shard_name} ({dl_size_mb:.2f} MB in {time.time() - t_dl:.1f}s)")
        
        container = WeftModelContainer(metadata={
            "repo_id": repo_id,
            "shard_name": shard_name,
            "base_rank": base_rank,
            "quant_engine": "weft-joint-itq"
        })
        
        t_q = time.time()
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            # Same skip rule as convert_model_to_weft (shared helper): embeddings, lm_head and
            # everything that is not a 2D weight (norms, biases) is stored raw in the shard
            # instead of being dropped.
            linear_keys = []
            for k in keys:
                probe = torch.empty([0] * len(f.get_slice(k).get_shape()))
                if is_dense_tensor(k, probe):
                    container.add_dense_tensor(k, f.get_tensor(k))
                else:
                    linear_keys.append(k)
            print(f"Factorizing {len(linear_keys)} linear matrices in {shard_name}...")
            
            for k_idx, k in enumerate(linear_keys):
                W = f.get_tensor(k).float()
                layer = factorize_linear_layer(
                    W,
                    base_rank=base_rank,
                    num_paths=2,
                    itq_iterations=itq_iterations
                )
                check_reconstruction_norm(k, W, layer)
                container.add_subbit_linear(k, layer)
                if (k_idx + 1) % 5 == 0 or (k_idx + 1) == len(linear_keys):
                    print(f"  [{k_idx+1}/{len(linear_keys)}] Processed {k:<55} -> {layer.bits_per_weight():.4f} BPW")
                    
        container.save(weft_shard_path)
        weft_size_mb = os.path.getsize(weft_shard_path) / 1e6
        ratio = dl_size_mb / max(0.01, weft_size_mb)
        print(f"Quantized shard saved: {weft_shard_path} ({weft_size_mb:.2f} MB | {ratio:.1f}x compression)")
        
        # Immediate cleanup of raw heavy file to strictly preserve disk capacity
        if os.path.exists(shard_path):
            os.remove(shard_path)
            print(f"Removed temporary raw shard {shard_path} (reclaimed {dl_size_mb:.2f} MB)")
            
        # Auto-update consolidated GGUF container
        try:
            from weft.export_subbit_gguf import export_multiple_weft_to_gguf
            all_shards = sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith("_subbit.weft")])
            if all_shards:
                gguf_target = os.path.join(output_dir, "model_consolidated_subbit.gguf")
                export_multiple_weft_to_gguf(all_shards, gguf_target)
        except Exception as e_gguf:
            print(f"Auto-GGUF consolidation skipped: {e_gguf}")

        gc.collect()

    # Clean temporary staging directory
    try:
        os.rmdir(temp_download_dir)
    except Exception:
        pass
        
    print(f"\n============================================================")
    print(f"Streaming Quantization Complete for {repo_id} in {time.time() - total_t0:.1f}s!")
    print(f"============================================================")


def stream_quantize_local_dir(
    input_dir: str,
    output_dir: str,
    quant_mode: str = "subbit",
    base_rank: int = 64,
    itq_iterations: int = 10,
    pack_int4: bool = False,
    num_shells: int = 1,
) -> dict:
    """
    Offline sharded streaming quantizer for local HF checkpoints containing *.safetensors
    plus config.json (and optional tokenizer.json). Recomputes manifest BPW directly from
    actual output container bytes (Gate G10).
    """
    from pathlib import Path
    from weft.e8_polytope import quantize_linear_e8

    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = {}
    cfg_file = in_path / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    tok_file = in_path / "tokenizer.json"
    if tok_file.exists():
        cfg["tokenizer_json"] = tok_file.read_text(encoding="utf-8")

    shards = sorted(in_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {input_dir}")

    shard_records = []
    total_payload_bits = 0
    total_nominal_params = 0

    for idx, shard_file in enumerate(shards):
        meta = dict(cfg) if idx == 0 else {"repo_id": str(in_path), "shard_name": shard_file.name}
        meta["quant_mode"] = quant_mode
        container = WeftModelContainer(metadata=meta)

        with safe_open(str(shard_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                total_nominal_params += int(t.numel())
                if is_dense_tensor(k, t):
                    container.add_dense_tensor(k, t)
                else:
                    layer_name = k[: -len(".weight")]
                    w_f = t.float()
                    if quant_mode == "e8":
                        e8 = quantize_linear_e8(w_f, num_shells=num_shells, pack_int4=pack_int4)
                        check_reconstruction_norm(k, w_f, e8)
                        container.add_e8_linear(layer_name, e8, pack_int4=pack_int4)
                    else:
                        sub = factorize_linear_layer(
                            w_f, base_rank=base_rank, num_paths=2, itq_iterations=itq_iterations
                        )
                        check_reconstruction_norm(k, w_f, sub)
                        container.add_subbit_linear(layer_name, sub)

        out_shard = out_path / f"{shard_file.stem}_{quant_mode}.weft"
        container.save(str(out_shard))
        file_bytes = out_shard.stat().st_size
        total_payload_bits += file_bytes * 8
        shard_records.append({
            "source_shard": shard_file.name,
            "weft_shard": out_shard.name,
            "size_bytes": file_bytes,
            "dense_tensors": len(container.dense),
            "subbit_layers": len(container.tensors),
            "e8_layers": len(container.e8_layers),
        })

    recomputed_bpw = total_payload_bits / max(total_nominal_params, 1)
    manifest = {
        "input_dir": str(in_path),
        "quant_mode": quant_mode,
        "pack_int4": pack_int4,
        "num_shards": len(shard_records),
        "total_nominal_params": total_nominal_params,
        "total_bytes": total_payload_bits // 8,
        "recomputed_file_bpw": round(recomputed_bpw, 4),
        "shards": shard_records,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, required=True, help="HF model repository ID")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save .weft shards")
    parser.add_argument("--base-rank", type=int, default=64, help="Base rank for factorizations")
    parser.add_argument("--itq-iterations", type=int, default=10, help="ITQ polar iterations")
    parser.add_argument("--max-shards", type=int, default=None, help="Limit number of shards to process")
    args = parser.parse_args()
    
    stream_quantize_hf_repo(
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        base_rank=args.base_rank,
        itq_iterations=args.itq_iterations,
        max_shards=args.max_shards
    )
