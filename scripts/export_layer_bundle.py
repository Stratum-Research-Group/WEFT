#!/usr/bin/env python3
"""Export a .weft model (or its first N layers) as a layer-dump bundle for the C++ checker.

The bundle holds dense float32 effective weights ([out,in] row-major, reconstructed from the
sub-bit factors) plus the per-stage activations that weft/serve_any.py produced for the given
input ids. csrc/cli/weft_layer_dump.cpp recomputes the forward pass in C++ and compares each stage.

Usage:
  python3 scripts/export_layer_bundle.py MODEL.weft [MORE_SHARDS...] --ids 1,2,3,4 --out model.wlb [--max-layers 2]
Dense weights are materialised in fp32: use --max-layers for real models (RAM = 4 bytes/param).

Format WLB1: text header lines, a line "END", then raw little-endian float32 blobs.
  cfg <key> <value> | ids <n> <i0..> | tensor <name> <ndim> <dims..> <float_offset> | expect <name> <ndim> <dims..> <float_offset>
"""
import argparse
import sys
import numpy as np
import torch

from weft.serve_any import UniversalSubBitModel

LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
NORMS = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
         "post_feedforward_layernorm", "self_attn.q_norm", "self_attn.k_norm"]


def export(model: UniversalSubBitModel, ids, out_path, max_layers=None, weights=True):
    a = model._arch()
    n_layers = model.detected_num_layers if not max_layers else min(max_layers, model.detected_num_layers)
    model.detected_num_layers = n_layers
    blobs, tensors, expects = [], [], []
    off = [0]

    def add(lst, name, t):
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype="<f4")
        lst.append((name, arr.shape, off[0]))
        blobs.append(arr.tobytes())
        off[0] += arr.size

    def lin(name):
        layer = model.get_layer(name)
        if layer is None:
            raise SystemExit(f"FAIL: missing factorized tensor {name}")
        with torch.no_grad():  # layer(x) includes the bias: subtract it, the bias is exported as its own tensor
            return (layer(torch.eye(layer.in_features)) - layer(torch.zeros(1, layer.in_features))).t()

    def lin_bias(name):
        layer = model.get_layer(name)
        return None if getattr(layer, "bias", None) is None else layer.bias

    emb = model.get_dense("model.embed_tokens.weight")
    if emb is None:
        raise SystemExit("FAIL: model.embed_tokens.weight is not stored dense; reconvert with the dense-embedding converter")
    if weights:
        add(tensors, "embed", emb)
    for l in range(n_layers if weights else 0):
        p = f"model.layers.{l}."
        for n in LIN:
            add(tensors, f"layer.{l}.{n}", lin(p + n + ".weight"))
            b = lin_bias(p + n + ".weight")
            if b is not None:
                add(tensors, f"layer.{l}.{n}.bias", b)
        for n in NORMS:
            w = model.get_dense(p + n + ".weight")
            if w is not None:
                add(tensors, f"layer.{l}.{n}", w)
    fn = model.get_dense("model.norm.weight")
    if fn is not None and weights:
        add(tensors, "model.norm", fn)
    head = model.get_dense("lm_head.weight")
    if head is not None and weights:
        add(tensors, "lm_head", head)

    trace = {}
    with torch.no_grad():
        model.forward(torch.tensor([ids]), trace=trace)
    for k, v in trace.items():
        add(expects, k, v[0])

    heads, kv, hd = a["num_heads"], a["num_kv_heads"], a["head_dim"]
    if not (heads and kv and hd):
        q = model.get_layer("model.layers.0.self_attn.q_proj.weight")
        k = model.get_layer("model.layers.0.self_attn.k_proj.weight")
        heads, kv, hd = model._heads(q.out_features, k.out_features)
    cfg = {"hidden": a["hidden"], "heads": heads, "kv_heads": kv, "head_dim": hd, "layers": n_layers,
           "vocab": emb.shape[0], "rope_theta": repr(a["rope_theta"]), "eps": repr(a["eps"]),
           "norm_offset": repr(a["norm_offset"]), "embed_scale": repr(a["embed_scale"]),
           "gelu": int(a["gelu"]), "attn_scale": repr(a["attn_scale"] or 0.0)}
    lines = ["WLB1"] + [f"cfg {k} {v}" for k, v in cfg.items()]
    lines.append("ids %d %s" % (len(ids), " ".join(map(str, ids))))
    for kind, lst in (("tensor", tensors), ("expect", expects)):
        for name, shape, o in lst:
            lines.append(f"{kind} {name} {len(shape)} {' '.join(map(str, shape))} {o}")
    lines.append("END")
    with open(out_path, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode())
        for b in blobs:
            f.write(b)
    print(f"wrote {out_path}: {len(tensors)} tensors, {len(expects)} expected stages, {off[0]*4/1e6:.1f} MB data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--ids", required=True, help="comma separated token ids, at least 3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--no-weights", action="store_true",
                    help="write only ids + expected stages; pair with weft_layer_dump --weft MODEL.weft (C++ reads the container)")
    ns = ap.parse_args()
    ids = [int(x) for x in ns.ids.split(",")]
    if len(ids) < 3:
        sys.exit("FAIL: need at least 3 ids (the decode check prefills n-2 tokens)")
    export(UniversalSubBitModel(ns.shards), ids, ns.out, ns.max_layers, weights=not ns.no_weights)


if __name__ == "__main__":
    main()
