"""Tests for weft/serve_worker.py (O11 option A) and collect_state_dict (converter scripts fix).
Run: python3 -m pytest tests/test_serve_worker.py -q -s"""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import torch

import weft.serve_worker as sw
from test_serve_any_dense import build_state_dict, convert
from weft.converter import collect_state_dict, convert_model_to_weft, is_dense_tensor
from weft.serve_any import UniversalSubBitModel


class FakeTok:
    eos_token_id = None
    chat_template = None

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) % 100 + 1 for c in text][:16]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + i % 26) for i in ids)


class FakeReader:
    def __init__(self, sd):
        self.sd = sd

    def keys(self):
        return list(self.sd)

    def get_tensor(self, k):
        return self.sd[k]


def _engine(path):
    e = sw.Engine.__new__(sw.Engine)
    e.model = UniversalSubBitModel([path])
    e.model_name = "t.weft"
    e.tok = FakeTok()
    return e


def test_collect_state_dict_keeps_dense_and_converts_end_to_end(tmp_path):
    sd = build_state_dict()
    sd["model.vision_tower.x.weight"] = torch.randn(4, 4)
    sd_all, fact, dense = collect_state_dict(FakeReader(sd))
    assert "model.vision_tower.x.weight" not in sd_all
    assert "model.embed_tokens.weight" in sd_all and "model.norm.weight" in sd_all and "lm_head.weight" in sd_all
    assert fact > 0 and dense > 0
    path = str(tmp_path / "m.weft")
    c, _ = convert_model_to_weft(sd_all, {"arch": "t"}, path, base_rank=16, adaptive_rank=False)
    assert {"model.embed_tokens.weight", "model.norm.weight"} <= set(c.dense)
    m = UniversalSubBitModel([path])
    logits, _ = m.forward(torch.tensor([[1, 2, 3]]))
    assert logits.shape[-1] == 128 and torch.isfinite(logits).all()


def test_generate_ids_cached_matches_full_pass(tmp_path):
    path = convert(tmp_path, "m.weft")
    m = UniversalSubBitModel([path])
    prompt = [3, 5, 7]
    got, reason = sw.generate_ids(m, prompt, 5, [])
    ids = torch.tensor([prompt])
    ref = []
    for _ in range(5):
        lg, _ = m.forward(ids)
        n = int(lg[0, -1].argmax())
        ref.append(n)
        ids = torch.cat([ids, torch.tensor([[n]])], 1)
    assert got == ref and reason == "length"


def test_http_chat_completion(tmp_path):
    path = convert(tmp_path, "m.weft")
    sw._LOCK = threading.Lock()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), sw.make_handler(_engine(path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(base + "/health"))["status"] == "ok"
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode(),
            headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req))
        assert r["usage"]["completion_tokens"] == 4 and len(r["choices"][0]["message"]["content"]) == 4
        req = urllib.request.Request(base + "/v1/completions", data=json.dumps(
            {"prompt": "hi", "max_tokens": 2, "stream": True}).encode())
        assert b"[DONE]" in urllib.request.urlopen(req).read()
    finally:
        srv.shutdown()
