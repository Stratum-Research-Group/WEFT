"""Role-based multi-agent council for WEFT (real version).

Replaces the earlier canned module. Same public names (MultiAgentCouncil,
deliberate_consensus) so existing imports keep working. Nothing in a result is
written by this module: every role's text is whatever its backend returned, and
every number is computed from those texts.

Flow (one pass):
  thinker      gets the question, writes an analysis.
  verifier     gets the question and the thinker's real output, audits it.
  synthesizer  gets the question and both real outputs, writes the final answer.
With rounds > 1 the thinker then sees the verifier's real critique and revises,
and the verifier audits the revision, before the synthesizer runs.

Backends: each role maps to an OpenAI-compatible chat endpoint
(weft.council.Member). Several roles may share one backend. If no backend is
configured the result says so (status "no_backends"); it never invents output.

Measured, not claimed (see MEASURE_NOTES):
  overlap          word-set Jaccard between stage outputs
  numeric          last number in each stage output, and whether they match
  verifier_stance  first word of the verifier's reply if it is AGREE/DISAGREE
                   (what the verifier model said, not proof it is right)
This module never reports a result as verified or as a consensus.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from weft.council import (Member, _post_json, call_member, jaccard,
                          last_number, measure_agreement)

ROLES = ("thinker", "verifier", "synthesizer")

ROLE_SYSTEM = {
    "thinker": "You are the Thinker. Work through the question step by step and give your answer. Be concise.",
    "verifier": ("You are the Verifier. Check the Thinker's answer for errors. Start your reply with exactly "
                 "AGREE or DISAGREE, then give your reasons in a few sentences."),
    "synthesizer": ("You are the Synthesizer. Using the question and the other members' replies, write the "
                    "final answer. Say plainly if the members disagree."),
}

MEASURE_NOTES = {
    "overlap": "word-set Jaccard between two stage outputs; textual overlap, not correctness",
    "numeric": "last number found in each stage output; numeric_agreement is the share matching the most common one",
    "verifier_stance": "AGREE/DISAGREE if the verifier's reply begins with it, else 'unparsed'; the model's own statement, not proof",
    "verified": "this council verifies nothing and reports no consensus; agreement is not truth",
}


def _stance(text: str) -> str:
    import re
    m = re.match(r"\W*(AGREE|DISAGREE)\b", text.strip(), re.I)
    return m.group(1).upper() if m else "unparsed"


def load_backends(spec: Any) -> Dict[str, Member]:
    """spec: dict role->member dict, a list of member dicts (assigned to the roles
    in order, reused cyclically), a JSON string, or a path to a JSON file."""
    if isinstance(spec, str):
        spec = json.loads(spec) if spec.lstrip()[:1] in "[{" else json.load(open(spec))
    if isinstance(spec, list):
        if not spec:
            raise ValueError("empty member list")
        members = [Member.from_dict(d) for d in spec]
        return {r: members[i % len(members)] for i, r in enumerate(ROLES)}
    out = {}
    for role, d in spec.items():
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; roles are {ROLES}")
        out[role] = d if isinstance(d, Member) else Member.from_dict({"name": role, **d} if "name" not in d else d)
    missing = [r for r in ROLES if r not in out]
    if missing:
        raise ValueError(f"missing roles: {missing}")
    return out


class MultiAgentCouncil:
    def __init__(self, backends: Optional[Dict[str, Member]] = None, post: Callable = _post_json):
        if backends is None:
            spec = os.environ.get("WEFT_AGENT_COUNCIL_MEMBERS", "")
            backends = load_backends(spec) if spec else {}
        self.backends = backends
        self.post = post
        self.specialists = {r: (self.backends[r].name if r in self.backends else None) for r in ROLES}

    def _call(self, role: str, user_content: str) -> Dict[str, Any]:
        m = self.backends[role]
        # Role instruction goes in the system slot, prepended to any member-level system text.
        sysmsg = ROLE_SYSTEM[role] + (("\n" + m.system) if m.system else "")
        member = Member(**{**m.__dict__, "system": sysmsg})
        rec = call_member(member, [{"role": "user", "content": user_content}], self.post)
        rec["role"] = role
        rec["backend"] = m.name
        return rec

    def deliberate_consensus(self, query: str, rounds: int = 1,
                             on_event: Optional[Callable[[dict], None]] = None) -> Dict[str, Any]:
        if not query or not query.strip():
            raise ValueError("empty query")
        t0 = time.perf_counter()
        base = {"object": "weft.agent_council", "query": query, "measure_notes": MEASURE_NOTES}
        if any(r not in self.backends for r in ROLES):
            return {**base, "status": "no_backends", "stages": [], "synthesis": None,
                    "error": ("no model backends configured; set WEFT_AGENT_COUNCIL_MEMBERS to a JSON file "
                              "mapping thinker/verifier/synthesizer to OpenAI-compatible endpoints"),
                    "wall_ms": 0.0}
        rounds = max(1, min(int(rounds), 3))
        stages: List[Dict[str, Any]] = []

        def run(role: str, content: str, rnd: int) -> Dict[str, Any]:
            rec = self._call(role, content)
            rec["round"] = rnd
            if role == "verifier":
                rec["stance"] = _stance(rec["text"]) if rec["ok"] else None
            stages.append(rec)
            if on_event:
                on_event({"event": "stage_done", **rec})
            return rec

        think = run("thinker", query, 1)
        ver = None
        if think["ok"]:
            ver = run("verifier", f"Question:\n{query}\n\nThinker's answer:\n{think['text']}", 1)
            for rnd in range(2, rounds + 1):
                if not ver["ok"]:
                    break
                t2 = run("thinker", f"Question:\n{query}\n\nYour previous answer:\n{think['text']}\n\n"
                                    f"Verifier's critique:\n{ver['text']}\n\nGive your revised answer.", rnd)
                if not t2["ok"]:
                    break
                think = t2
                ver = run("verifier", f"Question:\n{query}\n\nThinker's answer:\n{think['text']}", rnd)
        syn = None
        if think["ok"]:
            parts = f"Question:\n{query}\n\n[Thinker]\n{think['text']}"
            if ver and ver["ok"]:
                parts += f"\n\n[Verifier]\n{ver['text']}"
            syn = run("synthesizer", parts, rounds)

        final = {"thinker": think if think["ok"] else None,
                 "verifier": ver if ver and ver["ok"] else None,
                 "synthesizer": syn if syn and syn["ok"] else None}
        answered = [{"member": r, **v} for r, v in final.items() if v]
        agreement = measure_agreement(answered)
        measures = {
            "stages_ok": len(answered), "stages_expected": len(ROLES),
            "mean_pairwise_jaccard": agreement.get("mean_pairwise_jaccard"),
            "pairwise_jaccard": agreement.get("pairwise_jaccard"),
            "numeric_answers": agreement.get("numeric_answers"),
            "numeric_agreement": agreement.get("numeric_agreement"),
            "verifier_stance": final["verifier"]["stance"] if final["verifier"] else None,
        }
        status = "ok" if len(answered) == len(ROLES) else ("failed" if not answered else "degraded")
        return {**base, "status": status, "rounds_run": rounds if think["ok"] else 1,
                "stages": stages, "synthesis": final["synthesizer"]["text"] if final["synthesizer"] else None,
                "measures": measures, "errors": {s["role"]: s["error"] for s in stages if s.get("error")},
                "wall_ms": round((time.perf_counter() - t0) * 1000, 1)}


def serve(council: "MultiAgentCouncil", port: int = 8096, host: str = "127.0.0.1") -> None:
    """Tiny stdlib HTTP service.
    POST /v1/agent_council/deliberate         {"query","rounds"} -> JSON result
    POST /v1/agent_council/deliberate_stream  same, SSE: one event per real stage reply, then a final event
    GET  /healthz"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            self._send(200, {"ok": True, "roles": council.specialists}) if self.path == "/healthz" else self._send(404, {"error": "not found"})
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                q, rounds = body.get("query", ""), int(body.get("rounds", 1))
                if not str(q).strip():
                    return self._send(400, {"error": "empty query"})
            except (ValueError, TypeError) as e:
                return self._send(400, {"error": str(e)})
            if self.path == "/v1/agent_council/deliberate":
                res = council.deliberate_consensus(q, rounds)
                return self._send(503 if res["status"] == "no_backends" else 502 if res["status"] == "failed" else 200, res)
            if self.path == "/v1/agent_council/deliberate_stream":
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                def emit(ev):
                    self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n"); self.wfile.flush()
                res = council.deliberate_consensus(q, rounds, on_event=emit)
                emit({"event": "final", **res})
                return
            self._send(404, {"error": "not found"})
    ThreadingHTTPServer((host, port), H).serve_forever()


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Run the WEFT role council once against real backends.")
    ap.add_argument("--members", help="JSON file (role->member dict, or list of members)")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--serve", type=int, metavar="PORT", help="run the HTTP/SSE service instead of one query")
    ap.add_argument("query", nargs="?")
    a = ap.parse_args(argv)
    c = MultiAgentCouncil(load_backends(a.members) if a.members else None)
    if a.serve:
        serve(c, a.serve); return 0
    if not a.query:
        ap.error("query required")
    res = c.deliberate_consensus(a.query, a.rounds)
    print(json.dumps(res, indent=2))
    return 0 if res["status"] in ("ok", "degraded") else 1


if __name__ == "__main__":
    sys.exit(main())
