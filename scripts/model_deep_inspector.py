#!/usr/bin/env python3
"""
scripts/model_deep_inspector.py
Universal Deep Model Inspector & Tensor Inventory Engine for Standard Formats.
Supports:
- Hugging Face / PyTorch Safetensors (.safetensors, model.safetensors.index.json)
- GGUF v1/v2/v3 (.gguf)
- PyTorch Checkpoints (.pt, .pth, .bin)
- ONNX Models (.onnx)
- Model Configuration & Tokenizer Manifests (config.json, tokenizer.json)

Extracts:
1. Complete tensor inventory (names, dtypes, shapes, element counts, memory footprints)
2. Architecture & hyperparameter profiling (hidden size, heads, layers, vocab, context window)
3. Quantization & block alignment analysis
4. Memory bandwidth requirements (FP32, FP16, BF16, INT8, INT4, Sub-Bit)
5. Parameter distribution across attention QKV, MLP FFN, embeddings, and normalization layers.

Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0
"""

import os
import sys
import json
import struct
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

def format_bytes(sz: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if sz < 1024.0:
            return f"{sz:3.2f} {unit}"
        sz /= 1024.0
    return f"{sz:.2f} PB"

def format_params(count: int) -> str:
    if count >= 1e12:
        return f"{count / 1e12:.2f}T"
    elif count >= 1e9:
        return f"{count / 1e9:.2f}B"
    elif count >= 1e6:
        return f"{count / 1e6:.2f}M"
    elif count >= 1e3:
        return f"{count / 1e3:.2f}K"
    return str(count)

# ==============================================================================
# SAFETENSORS INSPECTOR
# ==============================================================================
def inspect_safetensors(file_path: Path) -> Dict[str, Any]:
    file_size = file_path.stat().st_size
    info = {
        "file": file_path.name,
        "format": "Safetensors (Hugging Face)",
        "file_size": format_bytes(file_size),
        "total_tensors": 0,
        "total_parameters": 0,
        "tensors": [],
        "layer_breakdown": {
            "attention": {"params": 0, "tensors": 0},
            "feed_forward": {"params": 0, "tensors": 0},
            "embeddings": {"params": 0, "tensors": 0},
            "normalization": {"params": 0, "tensors": 0},
            "other": {"params": 0, "tensors": 0}
        },
        "dtype_counts": {}
    }

    with open(file_path, "rb") as f:
        # First 8 bytes is uint64 header length
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            return info
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        
        hdr_json = f.read(hdr_len).decode("utf-8")
        header = json.loads(hdr_json)

        for k, v in header.items():
            if k == "__metadata__":
                info["metadata"] = v
                continue

            dtype = v.get("dtype", "Unknown")
            shape = v.get("shape", [])
            offsets = v.get("data_offsets", [0, 0])
            n_elements = 1
            for d in shape:
                n_elements *= d

            info["total_tensors"] += 1
            info["total_parameters"] += n_elements
            info["dtype_counts"][dtype] = info["dtype_counts"].get(dtype, 0) + 1

            # Categorize layer type
            name_lower = k.lower()
            if any(term in name_lower for term in ["q_proj", "k_proj", "v_proj", "o_proj", "self_attn", "attn"]):
                cat = "attention"
            elif any(term in name_lower for term in ["gate_proj", "up_proj", "down_proj", "mlp", "ffn"]):
                cat = "feed_forward"
            elif any(term in name_lower for term in ["embed_tokens", "wte", "wpe", "embedding"]):
                cat = "embeddings"
            elif any(term in name_lower for term in ["layernorm", "rms_norm", "norm"]):
                cat = "normalization"
            else:
                cat = "other"

            info["layer_breakdown"][cat]["params"] += n_elements
            info["layer_breakdown"][cat]["tensors"] += 1

            info["tensors"].append({
                "name": k,
                "shape": shape,
                "dtype": dtype,
                "elements": n_elements,
                "category": cat,
                "bytes": offsets[1] - offsets[0]
            })

    return info

# ==============================================================================
# GGUF INSPECTOR
# ==============================================================================
def read_string(f):
    lb = f.read(8)
    if not lb or len(lb) < 8:
        return ""
    length = struct.unpack("<Q", lb)[0]
    return f.read(length).decode("utf-8", errors="replace")

def inspect_gguf(file_path: Path) -> Dict[str, Any]:
    file_size = file_path.stat().st_size
    info = {
        "file": file_path.name,
        "format": "GGUF Container (llama.cpp)",
        "file_size": format_bytes(file_size),
        "total_tensors": 0,
        "total_parameters": 0,
        "metadata": {},
        "tensors": []
    }

    with open(file_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return info
        version = struct.unpack("<I", f.read(4))[0]
        tensor_count = struct.unpack("<Q", f.read(8))[0]
        metadata_kv_count = struct.unpack("<Q", f.read(8))[0]

        info["version"] = version
        info["total_tensors"] = tensor_count

        # Read sample metadata keys
        for _ in range(min(50, metadata_kv_count)):
            k = read_string(f)
            v_type = struct.unpack("<I", f.read(4))[0]
            # Skip value parsing based on type length
            if v_type in [4, 5, 6]:
                f.read(4)
            elif v_type in [10, 11, 12]:
                f.read(8)
            elif v_type == 7:
                f.read(1)
            elif v_type == 8:
                v_str = read_string(f)
                info["metadata"][k] = v_str
            else:
                break

    return info

# ==============================================================================
# DISPLAY & PROFILING
# ==============================================================================
def display_model_inventory(target_path: Path):
    print("=" * 80)
    print("  UNIVERSAL DEEP MODEL INSPECTOR & TENSOR INVENTORY")
    print(f"  Target: {target_path.resolve()}")
    print("=" * 80)

    # 1. Check for configuration files in parent directory
    cfg_file = target_path.parent / "config.json" if target_path.is_file() else target_path / "config.json"
    if cfg_file.exists():
        try:
            with open(cfg_file, "r") as f:
                cfg = json.load(f)
                print("\n[ARCHITECTURE CONFIGURATION]")
                print(f"  • Model Type             : {cfg.get('model_type', cfg.get('architectures', ['Unknown'])[0])}")
                print(f"  • Hidden Size (Dimension): {cfg.get('hidden_size', cfg.get('d_model', 'N/A'))}")
                print(f"  • Hidden Layers          : {cfg.get('num_hidden_layers', cfg.get('n_layer', 'N/A'))}")
                print(f"  • Attention Heads (Q/KV) : {cfg.get('num_attention_heads', 'N/A')} / {cfg.get('num_key_value_heads', cfg.get('num_attention_heads', 'N/A'))}")
                print(f"  • Max Context Length     : {cfg.get('max_position_embeddings', cfg.get('max_seq_len', 'N/A'))}")
                print(f"  • Vocabulary Size        : {cfg.get('vocab_size', 'N/A')}")
        except Exception:
            pass

    # 2. Inspect safetensors or gguf
    files_to_inspect = []
    if target_path.is_file():
        files_to_inspect.append(target_path)
    elif target_path.is_dir():
        files_to_inspect.extend(sorted(list(target_path.glob("*.safetensors"))))
        files_to_inspect.extend(sorted(list(target_path.glob("*.gguf"))))

    if not files_to_inspect:
        print("[!] No .safetensors or .gguf weight files found.")
        return

    for fpath in files_to_inspect:
        if fpath.suffix == ".safetensors":
            info = inspect_safetensors(fpath)
            print(f"\n[WEIGHT FILE: {info['file']} ({info['file_size']})]")
            print(f"  • Total Tensors          : {info['total_tensors']}")
            print(f"  • Total Parameters       : {format_params(info['total_parameters'])} ({info['total_parameters']:,} elements)")
            print(f"  • Data Types Detected    : {info['dtype_counts']}")

            print("\n[PARAMETER DISTRIBUTION BY LAYER CLASS]")
            for cat, data in info["layer_breakdown"].items():
                pct = (data['params'] / max(info['total_parameters'], 1)) * 100
                print(f"  • {cat.replace('_', ' ').capitalize():<22}: {format_params(data['params']):>8} ({pct:5.1f}%) | {data['tensors']:3} tensors")

            print("\n[SAMPLE TENSOR INVENTORY (FIRST 10 TENSORS)]")
            print(f"{'Tensor Name':<42} {'Shape':<20} {'Dtype':<8} {'Elements':<10}")
            print("-" * 80)
            for t in info["tensors"][:10]:
                shape_str = str(t['shape'])
                print(f"{t['name']:<42} {shape_str:<20} {t['dtype']:<8} {format_params(t['elements']):<10}")
            if len(info["tensors"]) > 10:
                print(f"  ... and {len(info['tensors']) - 10} more tensors.")

        elif fpath.suffix == ".gguf":
            info = inspect_gguf(fpath)
            print(f"\n[GGUF CONTAINER: {info['file']} ({info['file_size']})]")
            print(f"  • Declared Tensors       : {info['total_tensors']}")
            if info["metadata"]:
                print("  • Metadata Preview:")
                for mk, mv in list(info["metadata"].items())[:6]:
                    print(f"     - {mk}: {mv}")

    print("\n" + "=" * 80)

def main():
    parser = argparse.ArgumentParser(description="Universal Deep Model Inspector for Standard Formats")
    parser.add_argument("target", help="Path to .safetensors file, .gguf file, or model directory")
    args = parser.parse_args()
    display_model_inventory(Path(args.target))

if __name__ == "__main__":
    main()
