"""iris.percept — the relay to tailnet perception nodes. Pure pieces tested on canned
documents; the wire tested with a fake httpx. The one promise every test guards:
None means "run it locally", and nothing here ever raises into a gaze."""
import time

import pytest


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    from iris import percept
    monkeypatch.setattr(percept, "_nodes", {})
    monkeypatch.setattr(percept, "_nodes_at", 0.0)
    monkeypatch.setattr(percept, "_rr", 0)


def _spec(**over):
    s = {"enabled": True, "tag": "tag:percept", "port": 8000, "api_auth": "iris:secret",
         "timeout_s": 5, "refresh_s": 20}
    s.update(over)
    return s


def test_parse_peers_keeps_tagged_online_v4_and_drops_the_ghost():
    from iris import percept
    status = {"Peer": {
        "a": {"HostName": "percept-1", "TailscaleIPs": ["100.64.0.10", "fd7a::1"], "Online": False,
              "Tags": ["tag:percept"], "LastHandshake": "2026-09-04T01:00:00Z"},
        "b": {"HostName": "percept-1", "TailscaleIPs": ["100.64.0.11"], "Online": True,
              "Tags": ["tag:percept"], "LastHandshake": "2026-09-04T08:00:00Z"},
        "c": {"HostName": "forge-9", "TailscaleIPs": ["100.64.0.12"], "Online": True,
              "Tags": ["tag:forge"]},
        "d": {"HostName": "percept-2", "TailscaleIPs": ["fd7a::2"], "Online": True,
              "Tags": ["tag:percept"]},
    }}
    found = percept.parse_peers(status, tag="tag:percept", port=8000)
    assert list(found) == ["percept-1"]                       # forge excluded, v6-only excluded
    assert found["percept-1"]["url"] == "http://100.64.0.11:8000"   # the online one won
    assert "_hs" not in found["percept-1"]


def test_call_is_none_when_disabled_or_nobody_ready(monkeypatch):
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: None)
    assert percept.call("embed", data={"text": "x"}) is None
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    monkeypatch.setattr(percept, "refresh", lambda force=False: None)
    assert percept.call("embed", data={"text": "x"}) is None


class _Resp:
    def __init__(self, status, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def _ready(monkeypatch, urls):
    from iris import percept
    import httpx
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    monkeypatch.setattr(percept, "refresh", lambda force=False: None)
    # every node idle unless a test says otherwise
    monkeypatch.setattr(httpx, "get", lambda url, **kw: _Resp(200, {"ok": True, "queue": {}}))
    monkeypatch.setattr(percept, "_nodes", {
        f"n{i}": {"url": u, "online": True, "ready": True, "error": None} for i, u in enumerate(urls)})
    monkeypatch.setattr(percept, "_nodes_at", time.time())


def test_call_returns_the_first_200_and_sends_basic_auth(monkeypatch):
    from iris import percept
    import httpx
    _ready(monkeypatch, ["http://100.64.0.11:8000"])
    seen = {}

    def fake_post(url, **kw):
        seen["url"], seen["auth"], seen["files"], seen["data"] = url, kw["auth"], kw["files"], kw["data"]
        return _Resp(200, {"vector": [0.1, 0.2], "dim": 2})
    monkeypatch.setattr(httpx, "post", fake_post)
    out = percept.call("embed", image=b"PNG", filename="a.png", data={})
    assert out == {"vector": [0.1, 0.2], "dim": 2}
    assert seen["url"] == "http://100.64.0.11:8000/embed"
    assert seen["auth"] == ("iris", "secret")
    assert seen["files"]["image"][0] == "a.png" and seen["files"]["image"][1] == b"PNG"


def test_call_skips_a_dead_node_marks_it_down_and_round_robins(monkeypatch):
    from iris import percept
    import httpx
    _ready(monkeypatch, ["http://a:8000", "http://b:8000"])
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if url.startswith("http://a:"):
            raise httpx.ConnectError("refused")
        return _Resp(200, {"regions": []})
    monkeypatch.setattr(httpx, "post", fake_post)
    assert percept.call("segment", image=b"x", data={"prompts": "dog"}) == {"regions": []}
    assert calls == ["http://a:8000/segment", "http://b:8000/segment"]
    assert percept._nodes["n0"]["ready"] is False            # a is out until the next refresh
    # the next caller starts on the next node; only b is ready now so it goes straight there
    calls.clear()
    assert percept.call("segment", image=b"x", data={"prompts": "dog"}) == {"regions": []}
    assert calls == ["http://b:8000/segment"]


def test_call_treats_5xx_as_node_trouble_and_4xx_as_ours(monkeypatch):
    from iris import percept
    import httpx
    _ready(monkeypatch, ["http://a:8000", "http://b:8000"])
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return _Resp(503, text="loading") if url.startswith("http://a:") else _Resp(400, text="bad")
    monkeypatch.setattr(httpx, "post", fake_post)
    assert percept.call("see_pose", image=b"x", data={}) is None
    assert calls == ["http://a:8000/see_pose", "http://b:8000/see_pose"]
    assert percept._nodes["n0"]["ready"] is False            # the 503 node is down
    assert percept._nodes["n1"]["ready"] is True             # the 400 node is fine; we were wrong


def test_refresh_probes_only_online_peers_and_keeps_the_last_list_on_failure(monkeypatch):
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: _spec(refresh_s=0))
    doc = {"Peer": {
        "a": {"HostName": "p1", "TailscaleIPs": ["100.64.0.1"], "Online": True, "Tags": ["tag:percept"]},
        "b": {"HostName": "p2", "TailscaleIPs": ["100.64.0.2"], "Online": False, "Tags": ["tag:percept"]},
    }}
    probed = []
    monkeypatch.setattr(percept, "_status", lambda s: doc)
    monkeypatch.setattr(percept, "_probe", lambda url, timeout=3.0: (probed.append(url) or True, None))
    percept.refresh(force=True)
    assert probed == ["http://100.64.0.1:8000"]
    assert percept.ready_urls() == ["http://100.64.0.1:8000"]
    # tailscale hiccups → the roster stands
    monkeypatch.setattr(percept, "_status", lambda s: (_ for _ in ()).throw(RuntimeError("rc 1")))
    percept.refresh(force=True)
    assert percept.ready_urls() == ["http://100.64.0.1:8000"]


def test_door_gaze_routes_forward_to_irisd_when_percept_is_off(monkeypatch):
    """With percept disabled the door's /segment, /embed, /see_pose are the same
    verbatim relay they always were."""
    from iris import door, percept
    from fastapi.responses import Response
    monkeypatch.setattr(percept, "spec", lambda: None)
    forwarded = []

    async def fake_forward(path, request):
        forwarded.append(path)
        return Response(content=b'{"ok":1}', status_code=200, media_type="application/json")
    monkeypatch.setattr(door, "_forward", fake_forward)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    assert c.post("/segment", data={"prompts": "dog"}, files={"image": ("a.png", b"x")}).status_code == 200
    assert c.post("/embed", data={"text": "hello"}).status_code == 200
    assert c.post("/see_pose", files={"image": ("a.png", b"x")}).status_code == 200
    assert forwarded == ["segment", "embed", "see_pose"]


def test_door_gaze_route_answers_from_percept_and_falls_back_on_none(monkeypatch):
    from iris import door, percept
    from fastapi.responses import Response
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    answers = {"segment": {"regions": [{"prompt": "dog"}]}, "see_pose": None}
    seen = []

    def fake_call(gaze, *, image=None, filename="image.png", data=None):
        seen.append((gaze, image, filename, dict(data or {})))
        return answers[gaze]
    monkeypatch.setattr(percept, "call", fake_call)
    forwarded = []

    async def fake_forward(path, request):
        forwarded.append(path)
        return Response(content=b'{"local":1}', status_code=200, media_type="application/json")
    monkeypatch.setattr(door, "_forward", fake_forward)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/segment", data={"prompts": "dog", "confidence": "0.3"}, files={"image": ("a.png", b"PNG")})
    assert r.status_code == 200 and r.json() == {"regions": [{"prompt": "dog"}]}
    assert seen == [("segment", b"PNG", "a.png", {"prompts": "dog", "confidence": "0.3"})]
    assert forwarded == []
    r = c.post("/see_pose", files={"image": ("a.png", b"PNG")})       # node says None → irisd
    assert r.json() == {"local": 1} and forwarded == ["see_pose"]
    r = c.post("/see_pose", data={"image_path": "/Users/rob/x.png"})  # a Mac path never leaves
    assert forwarded == ["see_pose", "see_pose"] and len(seen) == 2


def test_call_routes_to_the_least_loaded_node_and_goes_local_when_all_are_busy(monkeypatch):
    """2026-09-05: one saturated node made relayed gazes 12–30 s. call() now asks each
    candidate's queue for the gaze's model and sends only under max_queue; every
    node busy → None → the Mac runs it itself, right now."""
    from iris import percept
    import httpx
    _ready(monkeypatch, ["http://a:8000", "http://b:8000"])
    monkeypatch.setattr(percept, "spec", lambda: _spec(max_queue=2))
    queues = {"http://a:8000": {"embed": 1, "sam3": 0, "pose": 0},
              "http://b:8000": {"embed": 0, "sam3": 3, "pose": 0}}
    posted = []

    def fake_get(url, **kw):
        base = url.rsplit("/", 1)[0]
        return _Resp(200, {"ok": True, "queue": queues[base]})

    def fake_post(url, **kw):
        posted.append(url)
        return _Resp(200, {"ok": 1})
    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)
    # embed: b has the shorter embed queue → b first
    assert percept.call("embed", data={"text": "x"}) == {"ok": 1}
    assert posted == ["http://b:8000/embed"]
    # segment: b's sam3 queue (3) is over the limit, a (0) is under → a, and only a
    posted.clear()
    assert percept.call("segment", image=b"x", data={"prompts": "dog"}) == {"ok": 1}
    assert posted == ["http://a:8000/segment"]
    # every node over the limit for this model → None, nothing posted
    queues["http://a:8000"]["sam3"] = 2
    posted.clear()
    assert percept.call("segment", image=b"x", data={"prompts": "dog"}) is None
    assert posted == []


def test_least_loaded_skips_nodes_that_do_not_answer_healthz(monkeypatch):
    from iris import percept
    import httpx

    def fake_get(url, **kw):
        if url.startswith("http://dead"):
            raise httpx.ConnectError("refused")
        return _Resp(200, {"queue": {"pose": 0}})
    monkeypatch.setattr(httpx, "get", fake_get)
    assert percept._least_loaded(["http://dead:8000", "http://ok:8000"], "see_pose", 1) == ["http://ok:8000"]
