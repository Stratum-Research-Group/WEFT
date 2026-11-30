import json, os, pytest
from weft.multi_agent_council import MultiAgentCouncil, load_backends, ROLES
from weft.council import Member

def mk(post, roles=ROLES):
    return MultiAgentCouncil({r: Member(name=r + "-m", base_url="http://x") for r in roles}, post=post)

def echo_post(url, payload, key, timeout):
    # Stub backend: reply text is derived only from what it was sent, so the test can prove prompt chaining.
    sys_ = payload["messages"][0]["content"]; user = payload["messages"][-1]["content"]
    if "Verifier" in sys_:
        return {"choices": [{"message": {"content": "AGREE the answer 42 holds"}}], "model": "stub"}
    if "Synthesizer" in sys_:
        return {"choices": [{"message": {"content": "FINAL saw:" + str("[Verifier]" in user) + " 42"}}], "model": "stub"}
    return {"choices": [{"message": {"content": "thinking: result is 42"}}], "model": "stub"}

def test_old_import_and_api_still_work():
    c = MultiAgentCouncil()
    assert hasattr(c, "deliberate_consensus") and hasattr(c, "specialists")

def test_no_backends_reports_honestly(monkeypatch):
    monkeypatch.delenv("WEFT_AGENT_COUNCIL_MEMBERS", raising=False)
    r = MultiAgentCouncil().deliberate_consensus("q")
    assert r["status"] == "no_backends" and r["synthesis"] is None and r["stages"] == []

def test_chain_and_measures():
    r = mk(echo_post).deliberate_consensus("what is 6*7")
    assert r["status"] == "ok"
    assert [s["role"] for s in r["stages"]] == list(ROLES)
    assert r["synthesis"] == "FINAL saw:True 42"
    assert r["measures"]["verifier_stance"] == "AGREE"
    assert r["measures"]["numeric_agreement"] == 1.0
    assert "CONSENSUS" not in json.dumps(r) and "verified" not in r["status"]

def test_text_comes_only_from_backend():
    r = mk(lambda u, p, k, t: {"choices": [{"message": {"content": "zzz-unique-9137"}}]}).deliberate_consensus("q")
    assert all(s["text"] == "zzz-unique-9137" for s in r["stages"])
    assert r["measures"]["verifier_stance"] == "unparsed"

def test_thinker_failure_skips_downstream():
    def post(u, p, k, t):
        raise OSError("boom")
    r = mk(post).deliberate_consensus("q")
    assert r["status"] == "failed" and len(r["stages"]) == 1 and r["synthesis"] is None
    assert "boom" in r["errors"]["thinker"]

def test_synth_failure_degrades():
    def post(u, p, k, t):
        if "Synthesizer" in p["messages"][0]["content"]:
            raise OSError("synth down")
        return echo_post(u, p, k, t)
    r = mk(post).deliberate_consensus("q")
    assert r["status"] == "degraded" and r["synthesis"] is None and r["measures"]["stages_ok"] == 2

def test_rounds_show_real_critique():
    seen = []
    def post(u, p, k, t):
        seen.append(p["messages"][-1]["content"]); return echo_post(u, p, k, t)
    r = mk(post).deliberate_consensus("q", rounds=2)
    assert [s["role"] for s in r["stages"]] == ["thinker", "verifier", "thinker", "verifier", "synthesizer"]
    assert any("AGREE the answer 42 holds" in s and "revised" in s for s in seen)

def test_load_backends_list_and_errors(tmp_path):
    b = load_backends([{"name": "a", "base_url": "http://x"}])
    assert set(b) == set(ROLES)
    with pytest.raises(ValueError): load_backends({"thinker": {"base_url": "http://x"}})
    with pytest.raises(ValueError): load_backends({"oracle": {"base_url": "http://x"}})

def test_empty_query():
    with pytest.raises(ValueError): mk(echo_post).deliberate_consensus("  ")

@pytest.mark.skipif(not os.environ.get("WEFT_AGENT_COUNCIL_MEMBERS"), reason="live backends not configured")
def test_live():
    r = MultiAgentCouncil().deliberate_consensus("What is 7 times 8?")
    assert r["status"] in ("ok", "degraded") and r["stages"][0]["text"]

def test_stream_events_and_http():
    import threading, urllib.request, http.server
    from weft.multi_agent_council import serve
    evs = []
    mk(echo_post).deliberate_consensus("q", on_event=evs.append)
    assert [e["role"] for e in evs] == list(ROLES)
    c = mk(echo_post)
    import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    threading.Thread(target=serve, args=(c, port), daemon=True).start()
    import time; time.sleep(0.3)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/agent_council/deliberate_stream",
                                 data=json.dumps({"query": "q"}).encode(), method="POST")
    body = urllib.request.urlopen(req, timeout=10).read().decode()
    events = [json.loads(l[6:]) for l in body.split("\n") if l.startswith("data: ")]
    assert [e["event"] for e in events] == ["stage_done"] * 3 + ["final"]
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/agent_council/deliberate", data=b'{"query":""}', method="POST")
    try: urllib.request.urlopen(req); assert False
    except urllib.error.HTTPError as e: assert e.code == 400

def test_stance_punctuation():
    from weft.multi_agent_council import _stance
    assert _stance("AGREE. Paris is right") == "AGREE"
    assert _stance("Disagree: no") == "DISAGREE"
    assert _stance("I agree") == "unparsed"

def test_replay_batch7_recorded_live_run():
    """tests/fixtures/council_live1.json is a real two-model run recorded in batch 7
    (qwen2.5-0.5b said 64, smollm2-360m said 7 * 8 = 56). Recompute its metrics from
    the recorded texts with the shared metric code and check they match what was stored."""
    from weft.council import measure_agreement
    rec = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "council_live1.json")))
    members = rec["rounds"][0]["members"]
    got = measure_agreement(members)
    want = rec["rounds"][0]["agreement"]
    for k in ("pairwise_jaccard", "numeric_answers", "numeric_agreement", "mean_pairwise_jaccard"):
        assert got[k] == want[k]
