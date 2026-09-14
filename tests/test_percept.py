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
    assert percept.call("pose", image=b"x", data={}) is None
    assert calls == ["http://a:8000/pose", "http://b:8000/pose"]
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


def test_local_gazes_are_plain_forwards_and_percept_routes_never_touch_irisd(monkeypatch):
    """Separate endpoints (2026-09-05). /segment /embed /see_pose ride the
    catch-all to irisd whatever percept is doing; /percept/* go to a node or 503."""
    from iris import door, percept
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    # irisd "lives" on a port nothing listens on: a forwarded gaze comes back as the
    # door's own 503 backend_down — proof it took the irisd path and not a node
    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    seen = []
    answers = {"segment": {"regions": [{"prompt": "dog"}]}, "embed": None}

    def fake_call(gaze, *, image=None, filename="image.png", data=None):
        seen.append((gaze, image, filename, dict(data or {})))
        return answers[gaze]
    monkeypatch.setattr(percept, "call", fake_call)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    # local routes: forwarded to irisd (dead here → 503 backend_down), percept.call never consulted
    for r in (c.post("/segment", data={"prompts": "dog"}, files={"image": ("a.png", b"x")}),
              c.post("/embed", data={"text": "hello"})):
        assert r.status_code == 503 and r.json()["reason"] == "backend_down" and "irisd" in r.json()["detail"]
    assert seen == []
    # percept route: answered by the node
    r = c.post("/percept/segment", data={"prompts": "dog", "confidence": "0.3"}, files={"image": ("a.png", b"PNG")})
    assert r.status_code == 200
    assert r.json() == {"regions": [{"prompt": "dog"}]}                      # the node's answer, unchanged
    assert seen == [("segment", b"PNG", "a.png", {"prompts": "dog", "confidence": "0.3", "polygon_verts": "16"})]
    # percept route with no node: 503 backend_down, NOT a fallback to irisd
    r = c.post("/percept/embed", data={"text": "hello"})
    assert r.status_code == 503 and r.json()["reason"] == "backend_down" and "percept" in r.json()["detail"]
    # nodes ready but every queue full (percept.call → None while snapshot lists a ready node): 503 busy
    monkeypatch.setattr(percept, "snapshot", lambda: {"enabled": True, "ready": ["percept-1"], "nodes": {}, "age_s": 1.0})
    r = c.post("/percept/embed", data={"text": "hello"})
    assert r.status_code == 503 and r.json()["reason"] == "busy"
    monkeypatch.setattr(percept, "snapshot", lambda: {"enabled": True, "ready": [], "nodes": {}, "age_s": 1.0})
    # image_path is read on the Mac and shipped as bytes
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".png"); os.write(fd, b"PNGBYTES"); os.close(fd)
    answers["embed"] = {"vector": [1.0], "dim": 1}
    r = c.post("/percept/embed", data={"image_path": path})
    assert r.status_code == 200 and seen[-1][1] == b"PNGBYTES" and seen[-1][2] == os.path.basename(path)
    os.unlink(path)


def test_percept_routes_503_when_percept_is_disabled(monkeypatch):
    from iris import door, percept
    monkeypatch.setattr(percept, "spec", lambda: None)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/pose", files={"image": ("a.png", b"x")})
    assert r.status_code == 503 and "disabled" in r.json()["detail"]


def test_percept_depth_route_forwards_to_node(monkeypatch):
    from iris import door, percept
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    seen = []

    def fake_call(gaze, *, image=None, filename="image.png", data=None):
        seen.append((gaze, image, filename, dict(data or {})))
        return {"depth_png_b64": "b64data", "min": 0.1, "max": 10.0, "width": 512, "height": 512}

    monkeypatch.setattr(percept, "call", fake_call)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/depth", files={"image": ("depth.png", b"PNG")})
    assert r.status_code == 200
    assert r.json()["depth_png_b64"] == "b64data"
    assert seen == [("depth", b"PNG", "depth.png", {})]

