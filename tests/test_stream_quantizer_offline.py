import json
import torch
from safetensors.torch import save_file

from tests.test_serve_any_e8_end_to_end import _build_tiny_llama_state_dict
from weft.serve_any import UniversalSubBitModel
from weft.stream_quantizer import stream_quantize_local_dir


def test_stream_quantize_local_dir_offline_and_gate_g10(tmp_path):
    sd, cfg = _build_tiny_llama_state_dict()
    in_dir = tmp_path / "hf_local"
    out_dir = tmp_path / "weft_out"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Split state_dict cleanly across 2 safetensors shards
    keys = list(sd.keys())
    half = len(keys) // 2
    save_file({k: sd[k] for k in keys[:half]}, str(in_dir / "model-00001-of-00002.safetensors"))
    save_file({k: sd[k] for k in keys[half:]}, str(in_dir / "model-00002-of-00002.safetensors"))

    manifest = stream_quantize_local_dir(str(in_dir), str(out_dir), quant_mode="e8", pack_int4=True)
    assert manifest["num_shards"] == 2
    expected_bytes = sum((out_dir / s["weft_shard"]).stat().st_size for s in manifest["shards"])
    assert manifest["total_bytes"] == expected_bytes
    assert abs(manifest["recomputed_file_bpw"] - (expected_bytes * 8 / manifest["total_nominal_params"])) < 1e-3

    shard_paths = [str(out_dir / s["weft_shard"]) for s in manifest["shards"]]
    model = UniversalSubBitModel(shard_paths)
    with torch.no_grad():
        logits, _ = model.forward(torch.tensor([[1, 2, 3, 4]]))
    assert logits.shape == (1, 4, cfg["vocab_size"])
