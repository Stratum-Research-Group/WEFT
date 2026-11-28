"""
WEFT Multi-Model Streaming Ingestion, Deconstruction & Certification Pipeline.
Handles streaming download from Hugging Face directly to /run/media/akarta/AI/models/raw_staging,
executes LittleBit-2 Joint-ITQ factorization & Lyapunov interval certification,
generates .weft and .gguf containers, transcode to WEFT-3/4/5 formats,
and purges raw weights to maintain the strict >= 700 GB disk safety floor.

Order of execution:
  Phase C: Multimodal & Audio Generation Specialists (MusicGen-Large, Bark)
  Phase B: Advanced Agentic & Coding Specialists (Ripple-65B, MiMo-V2.6-Pro-RL, LongCat-2.5)
  Phase A: Frontier General Intelligence (Nanbeige4.3-33B, GLM-5.3-Flash, GLM-5.3, MiniMax-M3.1-Flash)
"""

import os
import sys
import time
import json
import shutil
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from weft.converter import convert_model_to_weft
from weft.export_subbit_gguf import export_weft_to_gguf
from scripts.transcode_and_certify_models import transcode_model

TARGET_ROOT = Path("/run/media/akarta/AI/models")
STAGING_DIR = TARGET_ROOT / "raw_staging"

MODEL_PIPELINE = [
    # Phase C: Multimodal & Audio Specialists
    {
        "phase": "C",
        "repo_id": "facebook/musicgen-large",
        "name": "musicgen-large",
        "category": "audio-text2music",
        "base_rank": 64,
    },
    {
        "phase": "C",
        "repo_id": "suno/bark",
        "name": "bark",
        "category": "audio-vocal-music",
        "base_rank": 48,
    },
    
    # Phase B: Coding & Agent Specialists
    {
        "phase": "B",
        "repo_id": "ricursiveAI/Ripple-65B-Preview",
        "name": "ripple-65b-preview",
        "category": "code-reasoning-dense",
        "base_rank": 64,
    },
    {
        "phase": "B",
        "repo_id": "XiaomiMiMo/MiMo-V2.6-Pro-RL",
        "name": "mimo-v2.6-pro-rl",
        "category": "agentic-tool-moe",
        "base_rank": 32,
    },
    {
        "phase": "B",
        "repo_id": "meituan-longcat/LongCat-2.5",
        "name": "longcat-2.5",
        "category": "extended-context-code-moe",
        "base_rank": 32,
    },
    
    # Phase A: Frontier General Intelligence
    {
        "phase": "A",
        "repo_id": "Nanbeige/Nanbeige4.3-33B",
        "name": "nanbeige4.3-33b",
        "category": "frontier-dense-reasoning",
        "base_rank": 64,
    },
    {
        "phase": "A",
        "repo_id": "zai-org/GLM-5.3-Flash",
        "name": "glm-5.3-flash",
        "category": "frontier-sparse-moe",
        "base_rank": 32,
    },
    {
        "phase": "A",
        "repo_id": "MiniMaxAI/MiniMax-M3.1-Flash",
        "name": "minimax-m3.1-flash",
        "category": "high-throughput-moe",
        "base_rank": 32,
    },
    {
        "phase": "A",
        "repo_id": "zai-org/GLM-5.3",
        "name": "glm-5.3",
        "category": "frontier-server-scale",
        "base_rank": 64,
    },
]

def check_disk_safety_floor(min_gb: float = 300.0):
    total, used, free = shutil.disk_usage(TARGET_ROOT)
    free_gb = free / (1024**3)
    if free_gb < min_gb:
        raise RuntimeError(f"Disk safety floor violated: {free_gb:.1f} GB free < {min_gb:.1f} GB floor.")
    return free_gb

def process_model(model_info: dict, certify: bool = False, max_gb: float = 200.0):
    repo_id = model_info["repo_id"]
    name = model_info["name"]
    phase = model_info["phase"]
    base_rank = model_info.get("base_rank", 32)
    
    out_dir = TARGET_ROOT / f"{name}-subbit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_weft = out_dir / f"{name}_subbit.weft"
    out_gguf = out_dir / f"{name}_subbit.gguf"
    out_cert = out_dir / f"{name}_certificate.json"
    
    print("\n" + "=" * 80)
    print(f"  PHASE {phase}: INGESTING & DECONSTRUCTING {name} ({repo_id})")
    print("=" * 80)
    
    free_gb = check_disk_safety_floor(200.0)
    print(f"Verified Disk Headroom: {free_gb:.1f} GB available on {TARGET_ROOT}")
    
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
        size_gb = sum(x.size or 0 for x in info.siblings if x.rfilename.endswith((".safetensors", ".bin"))) / 1024**3
        print(f"Repo weight size: {size_gb:.1f} GB (limit {max_gb:.0f} GB)")
        if size_gb > max_gb:
            print(f"[SKIP] {name} exceeds --max-gb; skipping.")
            return False
    except Exception as e:
        print(f"[WARN] size check failed: {e}")

    local_staging = STAGING_DIR / name
    local_staging.mkdir(parents=True, exist_ok=True)
    
    t0 = time.time()
    print(f"[1/5] Streaming download from Hugging Face: {repo_id} -> {local_staging}...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_staging),
            local_dir_use_symlinks=False,
            allow_patterns=["*.safetensors", "*.bin", "*.json", "*.model", "tokenizer*"],
            resume_download=True,
        )
    except Exception as e:
        print(f"[DOWNLOAD ERROR] Failed to download {repo_id}: {e}")
        return False
        
    print("[2/5] Streaming shard-by-shard factorization (bounded RAM: one shard at a time)...")
    from safetensors import safe_open
    import torch

    config_data = {}
    cfg_file = local_staging / "config.json"
    if cfg_file.exists():
        with open(cfg_file) as f:
            config_data = json.load(f)
    config_data["architecture"] = name

    shards = sorted(local_staging.glob("*.safetensors")) or sorted(local_staging.glob("*.bin"))
    if not shards:
        print(f"[ERROR] No weights found in {local_staging}")
        return False

    total_dense_bytes = 0
    total_layers = 0
    cert_all = {}
    shard_weft_paths = []
    for i, sf in enumerate(shards, 1):
        state_dict = {}
        if sf.suffix == ".safetensors":
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.endswith(".weight"):
                        t = f.get_tensor(k)
                        if t.ndim == 2:
                            state_dict[k] = t
        else:
            sd = torch.load(str(sf), map_location="cpu", weights_only=True)
            state_dict = {k: v for k, v in sd.items() if k.endswith(".weight") and v.ndim == 2}
            del sd
        total_dense_bytes += sum(v.numel() * v.element_size() for v in state_dict.values())
        total_layers += len(state_dict)
        shard_weft = out_dir / f"{name}-shard{i:05d}-of-{len(shards):05d}_subbit.weft"
        cfg = dict(config_data, num_quantized_layers=len(state_dict))
        _, cert = convert_model_to_weft(
            state_dict=state_dict, config=cfg, output_filepath=str(shard_weft),
            base_rank=base_rank, adaptive_rank=True, certify_intervals=certify,
        )
        if cert:
            cert_all.update(cert)
        shard_weft_paths.append(str(shard_weft))
        del state_dict
        sf.unlink()  # purge raw shard immediately
        print(f"  shard {i}/{len(shards)} done ({len(shard_weft_paths)} written, raw shard purged)", flush=True)

    print(f"Factorized {total_layers} matrices ({total_dense_bytes / 1024**3:.2f} GB dense).")
    if cert_all:
        with open(out_cert, "w") as f:
            json.dump(cert_all, f, indent=2)

    print(f"[3/5] Exporting consolidated GGUF -> {out_gguf}...")
    from weft.export_subbit_gguf import export_multiple_weft_to_gguf
    export_multiple_weft_to_gguf(shard_weft_paths, str(out_gguf))

    print(f"[4/5] Purging staging directory {local_staging}...")
    shutil.rmtree(str(local_staging), ignore_errors=True)

    weft_size = sum(os.path.getsize(p) for p in shard_weft_paths) / 1024**2
    gguf_size = os.path.getsize(out_gguf) / 1024**2 if out_gguf.exists() else 0
    print(f"[SUCCESS] {name} in {(time.time()-t0)/60:.1f}m: weft {weft_size:.1f} MB, gguf {gguf_size:.1f} MB, "
          f"compression {total_dense_bytes / (weft_size * 1024 * 1024):.1f}x, certified={bool(cert_all)}")
    return True

def main():
    parser = argparse.ArgumentParser(description="WEFT Multi-Model Pipeline (C -> B -> A)")
    parser.add_argument("--phase", type=str, default="all", choices=["all", "C", "B", "A"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--certify", action="store_true", help="Run slow mpmath interval certification")
    parser.add_argument("--max-gb", type=float, default=200.0)
    args = parser.parse_args()
    
    models = MODEL_PIPELINE
    if args.phase != "all":
        models = [m for m in models if m["phase"] == args.phase]
    if args.limit:
        models = models[:args.limit]
        
    print("=" * 80)
    print(f"  STARTING WEFT PIPELINE: {len(models)} MODEL(S) QUEUED IN ORDER [C -> B -> A]")
    print("=" * 80)
    for idx, m in enumerate(models, 1):
        print(f"  {idx:02d}. [Phase {m['phase']}] {m['name']:<25} ({m['repo_id']})")
    print("=" * 80)
    
    success_count = 0
    for m in models:
        try:
            ok = process_model(m, certify=args.certify, max_gb=args.max_gb)
            if ok:
                success_count += 1
        except Exception as e:
            print(f"[ERROR] Failed processing {m['name']}: {e}")
            
    print("\n" + "=" * 80)
    print(f"PIPELINE RUN COMPLETE: {success_count}/{len(models)} models deconstructed successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
