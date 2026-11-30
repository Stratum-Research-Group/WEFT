"""Real multi-model council for WEFT.

Every member is an OpenAI-compatible chat endpoint (weft-server, llama.cpp
server, Ollama /v1, vLLM, ...). deliberate() calls each member over HTTP,
collects the text each backend actually returned, and computes agreement
metrics from those texts. Nothing in a result is canned: no member text, no
convergence number, no verification claim is produced by this module itself.

Metrics (all computed from the returned outputs, definitions in METRIC_NOTES):
  pairwise_jaccard      word-set overlap between two member answers
  mean_pairwise_jaccard mean over member pairs
  numeric_agreement     fraction of members whose last number equals the modal
                        last number (only when >= 2 members gave a number)
  medoid_member         member whose answer overlaps most with the others
Agreement here is textual overlap, not truth. Members that agree can all be
wrong; this module never claims a result is verified.
"""
from __future__ import annotations

import itertools
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

METRIC_NOTES = {
    "mean_pairwise_jaccard": "mean over member pairs of |A&B|/|A|B| on lowercase word sets; textual overlap, not correctness",
    "numeric_agreement": "share of members whose last number in the answer equals the most common last number; null if fewer than 2 members gave a number",
    "medoid_member": "(only with 3+ answering members) member whose answer has the highest mean Jaccard with the other members' answers; a measured most-central answer, not a synthesis",
    "verified": "this council does not verify anything; agreement is not proof",
}

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass
class Member:
    name: str
    base_url: str              # e.g. http://127.0.0.1:8091  (no trailing /v1)
    model: str = ""            # sent as "model" if set
    system: str = ""           # optional instruction given to this member
    api_key: str = ""
    max_tokens: int = 256
    temperature: float = 0.0
    timeout_s: float = 120.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Member":
        allowed = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - allowed
        if unknown:
            raise ValueError(f"unknown member fields: {sorted(unknown)}")
        if not d.get("name") or not d.get("base_url"):
            raise ValueError("member needs name and base_url")
        return cls(**d)


def _post_json(url: str, payload: dict, api_key: str, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def call_member(m: Member, messages: List[dict], post: Callable = _post_json) -> Dict[str, Any]:
    """One real chat call. Returns a record of what happened, errors included."""
    msgs = ([{"role": "system", "content": m.system}] if m.system else []) + messages
    payload: Dict[str, Any] = {"messages": msgs, "max_tokens": m.max_tokens,
                               "temperature": m.temperature, "stream": False}
    if m.model:
        payload["model"] = m.model
    url = m.base_url.rstrip("/") + "/v1/chat/completions"
    t0 = time.perf_counter()
    rec: Dict[str, Any] = {"member": m.name, "ok": False, "text": "", "error": None}
    try:
        resp = post(url, payload, m.api_key, m.timeout_s)
        choice = (resp.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        rec.update(ok=bool(text), text=text, finish_reason=choice.get("finish_reason"),
                   backend_model=resp.get("model"), usage=resp.get("usage"))
        if not text:
            rec["error"] = "empty completion"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return rec


def _words(t: str) -> set:
    return set(_WORD.findall(t.lower()))


def jaccard(a: str, b: str) -> Optional[float]:
    wa, wb = _words(a), _words(b)
    if not wa and not wb:
        return None
    return len(wa & wb) / len(wa | wb)


def last_number(t: str) -> Optional[str]:
    nums = _NUM.findall(t)
    if not nums:
        return None
    n = nums[-1].replace(",", "")
    try:
        f = float(n)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return n


def measure_agreement(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in records if r.get("ok")]
    out: Dict[str, Any] = {"members_ok": len(ok), "members_total": len(records),
                           "pairwise_jaccard": {}, "mean_pairwise_jaccard": None,
                           "numeric_answers": {}, "numeric_agreement": None, "medoid_member": None}
    if len(ok) < 2:
        return out
    scores: Dict[str, List[float]] = {r["member"]: [] for r in ok}
    vals = []
    for a, b in itertools.combinations(ok, 2):
        j = jaccard(a["text"], b["text"])
        if j is None:
            continue
        out["pairwise_jaccard"][f'{a["member"]}|{b["member"]}'] = round(j, 4)
        scores[a["member"]].append(j); scores[b["member"]].append(j)
        vals.append(j)
    if vals:
        out["mean_pairwise_jaccard"] = round(sum(vals) / len(vals), 4)
        means = {k: sum(v) / len(v) for k, v in scores.items() if v}
        if means and len(ok) >= 3:  # with 2 members every answer is equally central
            out["medoid_member"] = max(means, key=means.get)
    nums = {r["member"]: last_number(r["text"]) for r in ok}
    out["numeric_answers"] = nums
    given = [v for v in nums.values() if v is not None]
    if len(given) >= 2:
        mode = max(set(given), key=given.count)
        out["numeric_agreement"] = round(given.count(mode) / len(given), 4)
        out["modal_number"] = mode
    return out


def _review_prompt(query: str, own: str, others: Dict[str, str]) -> List[dict]:
    peers = "\n\n".join(f"[{n}]\n{t}" for n, t in others.items())
    return [{"role": "user", "content":
             f"Question:\n{query}\n\nYour previous answer:\n{own}\n\n"
             f"Other members' answers:\n{peers}\n\n"
             "Give your final answer to the question. Keep it short. Change it only if you find an actual error."}]


def deliberate(query: str, members: List[Member], rounds: int = 1,
               post: Callable = _post_json, on_event: Optional[Callable[[dict], None]] = None) -> Dict[str, Any]:
    """Run the council. rounds=1: independent answers. rounds>1: each later
    round shows every member the others' previous answers and asks again."""
    if not query or not query.strip():
        raise ValueError("empty query")
    if not members:
        raise ValueError("no members configured")
    rounds = max(1, min(int(rounds), 3))
    t0 = time.perf_counter()
    history: List[Dict[str, Any]] = []
    prev: Dict[str, str] = {}
    for rnd in range(1, rounds + 1):
        def run(m: Member, rnd=rnd):
            if rnd == 1:
                msgs = [{"role": "user", "content": query}]
            elif m.name in prev:
                msgs = _review_prompt(query, prev[m.name], {k: v for k, v in prev.items() if k != m.name})
            else:
                return {"member": m.name, "ok": False, "text": "", "error": "failed in earlier round", "latency_ms": 0.0}
            rec = call_member(m, msgs, post)
            rec["round"] = rnd
            if on_event:
                on_event({"event": "member_done", **rec})
            return rec
        with ThreadPoolExecutor(max_workers=len(members)) as ex:
            recs = list(ex.map(run, members))
        agreement = measure_agreement(recs)
        history.append({"round": rnd, "members": recs, "agreement": agreement})
        prev = {r["member"]: r["text"] for r in recs if r["ok"]}
        if len(prev) < 2:
            break
    last = history[-1]
    status = "ok" if last["agreement"]["members_ok"] == len(members) else (
        "degraded" if last["agreement"]["members_ok"] >= 1 else "failed")
    return {"object": "weft.council.deliberation", "status": status, "query": query,
            "rounds_run": len(history), "rounds": history, "final_agreement": last["agreement"],
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1), "metric_notes": METRIC_NOTES}


def load_members(spec: Any) -> List[Member]:
    """spec: list of dicts, or a JSON file path, or a JSON string."""
    if isinstance(spec, str):
        spec = json.load(open(spec)) if not spec.lstrip().startswith("[") else json.loads(spec)
    ms = [Member.from_dict(d) for d in spec]
    names = [m.name for m in ms]
    if len(set(names)) != len(names):
        raise ValueError("duplicate member names")
    return ms
