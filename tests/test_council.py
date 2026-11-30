"""Council tests. Stub backends test plumbing and metric arithmetic only.
test_live_* run only when WEFT_COUNCIL_LIVE_MEMBERS points at real endpoints."""
import json, os, threading, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from weft.council import Member, deliberate, jaccard, last_number, measure_agreement, load_members
from weft.council_server import make_handler


def stub_backend(reply_fn, model="stub-model"):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            b = b'{"data": []}'
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            txt = reply_fn(body)
            if txt is None:
                self.send_response(500); self.end_headers(); return
            b = json.dumps({"model": model, "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


def test_outputs_are_backend_outputs_not_canned():
    tok = uuid.uuid4().hex
    s1, u1 = stub_backend(lambda b: f"answer {tok} is 56")
    s2, u2 = stub_backend(lambda b: "the result is 56")
    r = deliberate("what is 7*8", [Member("a", u1), Member("b", u2)])
    texts = {m["member"]: m["text"] for m in r["rounds"][0]["members"]}
    assert tok in texts["a"] and texts["b"] == "the result is 56"
    assert r["final_agreement"]["numeric_agreement"] == 1.0
    blob = json.dumps(r).lower()
    for banned in ("convergence", "lean 4", "315", "verified across"):
        assert banned not in blob
    s1.shutdown(); s2.shutdown()


def test_agreement_arithmetic():
    assert jaccard("a b c", "a b c") == 1.0
    assert jaccard("a b", "c d") == 0.0
    assert abs(jaccard("a b c", "a b d") - 0.5) < 1e-9
    assert last_number("it is 1,234.0 or 56") == "56"
    recs = [{"member": "x", "ok": True, "text": "42"}, {"member": "y", "ok": True, "text": "41"},
            {"member": "z", "ok": True, "text": "42"}]
    ag = measure_agreement(recs)
    assert ag["numeric_agreement"] == round(2 / 3, 4) and ag["modal_number"] == "42"


def test_disagreement_is_reported_as_disagreement():
    s1, u1 = stub_backend(lambda b: "alpha beta gamma 1")
    s2, u2 = stub_backend(lambda b: "delta epsilon zeta 2")
    r = deliberate("q", [Member("a", u1), Member("b", u2)])
    assert r["final_agreement"]["mean_pairwise_jaccard"] == 0.0
    assert r["final_agreement"]["numeric_agreement"] == 0.5
    s1.shutdown(); s2.shutdown()


def test_failed_member_recorded_not_hidden():
    s1, u1 = stub_backend(lambda b: "ok 5")
    s2, u2 = stub_backend(lambda b: None)
    r = deliberate("q", [Member("a", u1), Member("dead", u2), Member("gone", "http://127.0.0.1:1", timeout_s=2)])
    by = {m["member"]: m for m in r["rounds"][0]["members"]}
    assert by["a"]["ok"] and not by["dead"]["ok"] and not by["gone"]["ok"]
    assert by["dead"]["error"] and by["gone"]["error"]
    assert r["status"] == "degraded" and r["final_agreement"]["members_ok"] == 1
    assert r["final_agreement"]["mean_pairwise_jaccard"] is None
    s1.shutdown(); s2.shutdown()


def test_all_fail_status():
    r = deliberate("q", [Member("gone", "http://127.0.0.1:1", timeout_s=2)])
    assert r["status"] == "failed"


def test_round2_shows_peers_real_answers():
    seen = []
    def fa(b):
        seen.append(b["messages"][-1]["content"]); return "first A 9" if len(seen) <= 2 else "final A 9"
    s1, u1 = stub_backend(fa)
    s2, u2 = stub_backend(lambda b: "first B 9")
    r = deliberate("q", [Member("a", u1), Member("b", u2)], rounds=2)
    assert r["rounds_run"] == 2
    r2 = [x for x in seen if "Other members' answers" in x]
    assert r2 and "first B 9" in r2[0]
    s1.shutdown(); s2.shutdown()


def test_system_prompt_and_model_forwarded():
    got = {}
    def fa(b): got.update(b); return "x"
    s1, u1 = stub_backend(fa)
    deliberate("q", [Member("a", u1, model="m1", system="be terse")])
    assert got["model"] == "m1" and got["messages"][0] == {"role": "system", "content": "be terse"}
    s1.shutdown()


def test_member_validation():
    with pytest.raises(ValueError): Member.from_dict({"name": "a"})
    with pytest.raises(ValueError): Member.from_dict({"name": "a", "base_url": "u", "bogus": 1})
    with pytest.raises(ValueError): load_members([{"name": "a", "base_url": "u"}, {"name": "a", "base_url": "v"}])
    with pytest.raises(ValueError): deliberate("", [Member("a", "u")])


def _serve(members):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(members))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()


def test_http_endpoints():
    s1, u1 = stub_backend(lambda b: "one 3")
    s2, u2 = stub_backend(lambda b: "two 3")
    srv, url = _serve([Member("a", u1), Member("b", u2)])
    code, body = _post(url + "/v1/council/deliberate", {"query": "q"})
    assert code == 200 and json.loads(body)["status"] == "ok"
    assert _post(url + "/v1/council/deliberate", {"query": ""})[0] == 400
    assert _post(url + "/v1/council/deliberate", {"query": "q", "members": ["nope"]})[0] == 400
    assert _post(url + "/v1/council/deliberate", {"query": "q", "members": ["a"]})[0] == 200
    code, body = _post(url + "/v1/council/deliberate_stream", {"query": "q"})
    evs = [json.loads(l[6:]) for l in body.split("\n\n") if l.startswith("data: ")]
    assert [e["event"] for e in evs].count("member_done") == 2 and evs[-1]["event"] == "final"
    assert _post(url + "/nope", {})[0] == 404
    with urllib.request.urlopen(url + "/healthz", timeout=10) as r: assert r.status == 200
    srv.shutdown(); s1.shutdown(); s2.shutdown()


def test_http_all_members_down_is_502():
    srv, url = _serve([Member("gone", "http://127.0.0.1:1", timeout_s=2)])
    assert _post(url + "/v1/council/deliberate", {"query": "q"})[0] == 502
    srv.shutdown()


@pytest.mark.skipif(not os.environ.get("WEFT_COUNCIL_LIVE_MEMBERS"), reason="set WEFT_COUNCIL_LIVE_MEMBERS to a members JSON file")
def test_live_real_models():
    ms = load_members(os.environ["WEFT_COUNCIL_LIVE_MEMBERS"])
    r = deliberate("What is 7 times 8? Answer with the number.", ms)
    ok = [m for m in r["rounds"][0]["members"] if m["ok"]]
    assert len(ok) >= 2, r
    assert len({m["backend_model"] for m in ok}) >= 1
