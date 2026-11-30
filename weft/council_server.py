"""HTTP front for weft.council (stdlib only).

  python -m weft.council_server --members members.json --port 8095

POST /v1/council/deliberate         {"query": "...", "rounds": 1, "members": ["a","b"]}
POST /v1/council/deliberate_stream  same body, Server-Sent Events, one event per real member reply
GET  /v1/council/members            configured members (no keys)
GET  /healthz                       probes each member's /v1/models (real reachability)

Members are fixed at startup; requests can only pick among them by name
(no request-supplied URLs). Binds 127.0.0.1 unless --host is given.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List

from weft.council import Member, deliberate, load_members

MAX_BODY = 64 * 1024
MAX_QUERY = 8000


def make_handler(members: List[Member], post=None):
    kw = {"post": post} if post else {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _parse(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                self._send(413, {"error": "body too large"}); return None
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                q = body.get("query")
                if not isinstance(q, str) or not q.strip() or len(q) > MAX_QUERY:
                    raise ValueError("query must be a non-empty string up to %d chars" % MAX_QUERY)
                names = body.get("members")
                sel = members
                if names is not None:
                    by = {m.name: m for m in members}
                    bad = [x for x in names if x not in by]
                    if bad or not names:
                        raise ValueError(f"unknown members {bad}; configured: {list(by)}")
                    sel = [by[x] for x in names]
                return q, int(body.get("rounds", 1)), sel
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                self._send(400, {"error": str(e)}); return None

        def do_GET(self):
            if self.path == "/v1/council/members":
                return self._send(200, {"members": [{"name": m.name, "base_url": m.base_url, "model": m.model,
                                                       "has_system_prompt": bool(m.system)} for m in members]})
            if self.path == "/healthz":
                res = {}
                for m in members:
                    try:
                        with urllib.request.urlopen(m.base_url.rstrip("/") + "/v1/models", timeout=5) as r:
                            res[m.name] = {"reachable": True, "http": r.status}
                    except Exception as e:  # noqa: BLE001
                        res[m.name] = {"reachable": False, "error": f"{type(e).__name__}: {e}"}
                ok = all(v["reachable"] for v in res.values())
                return self._send(200 if ok else 503, {"members": res})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/v1/council/deliberate":
                p = self._parse()
                if p is None: return
                q, rounds, sel = p
                res = deliberate(q, sel, rounds, **kw)
                return self._send(502 if res["status"] == "failed" else 200, res)
            if self.path == "/v1/council/deliberate_stream":
                p = self._parse()
                if p is None: return
                q, rounds, sel = p
                qu: "queue.Queue" = queue.Queue()
                def work():
                    try:
                        res = deliberate(q, sel, rounds, on_event=qu.put, **kw)
                        qu.put({"event": "final", **res})
                    except Exception as e:  # noqa: BLE001
                        qu.put({"event": "error", "error": str(e)})
                    qu.put(None)
                threading.Thread(target=work, daemon=True).start()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                while True:
                    ev = qu.get()
                    if ev is None: break
                    self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    self.wfile.flush()
                return
            self._send(404, {"error": "not found"})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="JSON file or JSON string: [{name, base_url, model?, system?, max_tokens?, ...}]")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    a = ap.parse_args()
    ms = load_members(a.members)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(ms))
    print(f"council on {a.host}:{a.port} members={[m.name for m in ms]}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
