"""
WEFT Python worker for weft-server (O11 option A).

weft-server (C++) accepts the HTTP request and, when WEFT_PY_WORKER=host:port is set, forwards
/v1/chat/completions and /v1/completions here. This worker runs the verified weft/serve_any.py
forward pass (causal, RoPE, config eps, Gemma offset) and a HuggingFace tokenizer. Real text,
CPU only, slow: every step is a Python/torch forward, no AVX-512 kernels.

    python3 -m weft.serve_worker model.weft --tokenizer /path/to/hf_model_dir --port 8092
    WEFT_PY_WORKER=127.0.0.1:8092 ./build/weft-server model.weft 8091

Greedy decoding by default; temperature/top_k are honoured. stream=true returns SSE chunks
(generated first, then sent: it is not incremental).
"""
import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional

import torch

from weft.chat_template import get_chat_stop_token_ids, render_chat_messages
from weft.serve_any import load_universal_subbit_model

_LOCK = None


def sample_next(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature is None or temperature <= 0:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if top_k and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.numel()))
        logits = logits.masked_fill(logits < v[-1], float("-inf"))
    return int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())


def generate_ids(model, prompt_ids: List[int], max_new_tokens: int, eos_ids: List[int],
                 temperature: float = 0.0, top_k: int = 50) -> (List[int], str):
    """KV-cached decode. Returns (new_ids, finish_reason)."""
    out: List[int] = []
    with torch.no_grad():
        ids = torch.tensor([prompt_ids], dtype=torch.long)
        cache = {}
        logits, cache = model.forward(ids, kv_cache=cache)
        for _ in range(max_new_tokens):
            nxt = sample_next(logits[0, -1], temperature, top_k)
            if nxt in eos_ids:
                return out, "stop"
            out.append(nxt)
            logits, cache = model.forward(torch.tensor([[nxt]], dtype=torch.long), kv_cache=cache)
    return out, "length"


class Engine:
    def __init__(self, shards: List[str], tokenizer_dir: Optional[str], model_name: str):
        self.model = load_universal_subbit_model(shards)
        self.model_name = model_name
        self.tok = None
        if tokenizer_dir:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    def eos_ids(self) -> List[int]:
        e = self.model.config.get("eos_token_id")
        ids = [e] if isinstance(e, int) else list(e or [])
        if self.tok is not None:
            for tid in get_chat_stop_token_ids(self.tok):
                if tid not in ids:
                    ids.append(tid)
        return ids

    def prompt_ids(self, body: dict) -> List[int]:
        if self.tok is None:
            raise ValueError("no tokenizer: start the worker with --tokenizer <hf model dir>")
        if "messages" in body:
            if getattr(self.tok, "chat_template", None):
                text = render_chat_messages(body["messages"], tokenizer=self.tok, add_generation_prompt=True)
            else:
                text = "\n".join(f'{m.get("role", "user")}: {m.get("content", "")}' for m in body["messages"]) + "\nassistant:"
            return self.tok(text, add_special_tokens=False)["input_ids"]
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        return self.tok(prompt)["input_ids"]

    def complete(self, body: dict) -> dict:
        ids = self.prompt_ids(body)
        max_new = int(body.get("max_tokens") or 64)
        t0 = time.time()
        new_ids, reason = generate_ids(self.model, ids, max_new, self.eos_ids(),
                                       float(body.get("temperature") or 0.0), int(body.get("top_k") or 50))
        dt = max(time.time() - t0, 1e-9)
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        return {"text": text, "finish": reason, "prompt_tokens": len(ids), "completion_tokens": len(new_ids),
                "tok_per_s": len(new_ids) / dt}


def make_handler(engine: Engine):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict, headers=None):
            data = (json.dumps(obj) + "\n").encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/health"):
                self._send(200, {"status": "ok", "backend": "python-serve_any", "tokenizer": engine.tok is not None})
            elif self.path.startswith("/v1/models"):
                self._send(200, {"object": "list", "data": [{"id": engine.model_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not (self.path.startswith("/v1/chat/completions") or self.path.startswith("/v1/completions")):
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                with _LOCK:
                    r = engine.complete(body)
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # report, never fake text
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            chat = self.path.startswith("/v1/chat/completions")
            cid = "cmpl-" + uuid.uuid4().hex[:12]
            usage = {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                     "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}
            if body.get("stream"):
                delta = {"index": 0, "delta": {"role": "assistant", "content": r["text"]}, "finish_reason": None} if chat \
                    else {"index": 0, "text": r["text"], "finish_reason": None}
                last = {"index": 0, "delta": {}, "finish_reason": r["finish"]} if chat \
                    else {"index": 0, "text": "", "finish_reason": r["finish"]}
                obj = "chat.completion.chunk" if chat else "text_completion"
                payload = "".join(f"data: {json.dumps({'id': cid, 'object': obj, 'model': engine.model_name, 'choices': [c]})}\n\n"
                                  for c in (delta, last)) + "data: [DONE]\n\n"
                data = payload.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(data)
                return
            choice = {"index": 0, "message": {"role": "assistant", "content": r["text"]}, "finish_reason": r["finish"]} if chat \
                else {"index": 0, "text": r["text"], "finish_reason": r["finish"]}
            self._send(200, {"id": cid, "object": "chat.completion" if chat else "text_completion",
                             "model": engine.model_name, "choices": [choice], "usage": usage,
                             "weft": {"backend": "python-serve_any", "tok_per_s": round(r["tok_per_s"], 3)}})
    return H


def main():
    global _LOCK
    import threading
    _LOCK = threading.Lock()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", help=".weft file(s)")
    ap.add_argument("--tokenizer", help="HF model/tokenizer directory or hub id")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    eng = Engine(a.shards, a.tokenizer, a.shards[0].rsplit("/", 1)[-1])
    print(f"[weft-py-worker] {eng.model.summary()}", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng))
    print(f"[weft-py-worker] listening on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
