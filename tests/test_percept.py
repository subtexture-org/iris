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


def _nodes_mode(monkeypatch):
    """The door picks the backend by percept.mode(), and the relay reads percept.spec():
    a test of nodes mode pins both."""
    from iris import percept
    monkeypatch.setattr(percept, "mode", lambda: "nodes")
    monkeypatch.setattr(percept, "spec", lambda: _spec())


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
    _nodes_mode(monkeypatch)
    # irisd "lives" on a port nothing listens on: a forwarded gaze comes back as the
    # door's own 503 backend_down — proof it took the irisd path and not a node
    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    seen = []
    answers = {"segment": (200, b'{"regions": [{"prompt": "dog"}]}', "application/json"),
               "embed": None}

    def fake_forward(gaze, body, content_type):
        seen.append((gaze, body, content_type))
        return answers[gaze]
    monkeypatch.setattr(percept, "forward", fake_forward)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    # local routes: forwarded to irisd (dead here → 503 backend_down), percept never consulted
    for r in (c.post("/segment", data={"prompts": "dog"}, files={"image": ("a.png", b"x")}),
              c.post("/embed", data={"text": "hello"})):
        assert r.status_code == 503 and r.json()["reason"] == "backend_down" and "irisd" in r.json()["detail"]
    assert seen == []
    # percept route: the caller's bytes reach the node and the node's bytes come back
    r = c.post("/percept/segment", data={"prompts": "dog", "confidence": "0.3"}, files={"image": ("a.png", b"PNG")})
    assert r.status_code == 200
    assert r.json() == {"regions": [{"prompt": "dog"}]}                      # the node's answer, unchanged
    gaze, body, ctype = seen[-1]
    assert gaze == "segment" and ctype.startswith("multipart/form-data")
    assert b"PNG" in body and b'name="prompts"' in body and b'name="confidence"' in body
    assert b"polygon_verts" not in body                    # the door invents no defaults
    # percept route with no node: 503 backend_down, NOT a fallback to irisd
    r = c.post("/percept/embed", data={"text": "hello"})
    assert r.status_code == 503 and r.json()["reason"] == "backend_down" and "percept" in r.json()["detail"]
    # never `busy`: a busy node queues; forward → None only when every ready node failed
    monkeypatch.setattr(percept, "snapshot", lambda: {"enabled": True, "ready": ["percept-1"], "nodes": {}, "age_s": 1.0})
    r = c.post("/percept/embed", data={"text": "hello"})
    assert r.status_code == 503 and r.json()["reason"] == "backend_down"


def test_percept_route_returns_the_nodes_status_and_bytes_verbatim(monkeypatch):
    """A 4xx from the node is the node's answer, not something the door rewrites."""
    from iris import door, percept
    _nodes_mode(monkeypatch)
    monkeypatch.setattr(percept, "forward",
                        lambda gaze, body, ctype: (422, b'{"detail": "prompts required"}', "application/json"))
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/segment", files={"image": ("a.png", b"PNG")})
    assert r.status_code == 422 and r.json() == {"detail": "prompts required"}
    assert not any(h.lower().startswith("x-iris") for h in r.headers)


def test_percept_routes_503_when_percept_is_disabled(monkeypatch):
    from iris import door, percept
    monkeypatch.setattr(percept, "mode", lambda: "off")
    monkeypatch.setattr(percept, "spec", lambda: None)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/pose", files={"image": ("a.png", b"x")})
    assert r.status_code == 503 and "disabled" in r.json()["detail"]


def test_local_mode_sends_percept_routes_to_irisd_and_refuses_depth(monkeypatch):
    """percept.mode local (the shipped default): /percept/segment, /percept/embed and
    /percept/pose reach irisd's /segment, /embed and /see_pose with the caller's bytes,
    no node is consulted, and /percept/depth answers 503 because irisd has no depth
    model."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from fastapi.testclient import TestClient
    from iris import door, percept

    seen = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            seen.append((self.path, self.headers.get("content-type"), body))
            payload = b'{"from": "irisd"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert percept.mode() == "local"                       # the packaged default
        monkeypatch.setattr(door, "_mlx_base", lambda: f"http://127.0.0.1:{srv.server_address[1]}")
        monkeypatch.setattr(percept, "forward",
                            lambda *a: pytest.fail("local mode must not use a percept node"))
        c = TestClient(door.app)
        for route, upstream in (("segment", "/segment"), ("embed", "/embed"), ("pose", "/see_pose")):
            r = c.post(f"/percept/{route}", data={"prompts": "dog"}, files={"image": ("a.png", b"PNG")})
            assert r.status_code == 200 and r.json() == {"from": "irisd"}, route
            path, ctype, body = seen[-1]
            assert path == upstream
            assert ctype.startswith("multipart/form-data") and b"PNG" in body
        r = c.post("/percept/depth", files={"image": ("a.png", b"PNG")})
        assert r.status_code == 503 and r.json()["reason"] == "backend_down"
        assert "depth" in r.json()["detail"]
        assert len(seen) == 3                                  # depth never reached irisd
    finally:
        srv.shutdown()


def test_percept_depth_route_forwards_to_node(monkeypatch):
    from iris import door, percept
    _nodes_mode(monkeypatch)
    seen = []

    def fake_forward(gaze, body, content_type):
        seen.append((gaze, body, content_type))
        return 200, b'{"depth_png_b64": "b64data", "min": 0.1, "max": 10.0}', "application/json"

    monkeypatch.setattr(percept, "forward", fake_forward)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/depth", files={"image": ("depth.png", b"PNG")})
    assert r.status_code == 200
    assert r.json()["depth_png_b64"] == "b64data"
    assert seen[0][0] == "depth" and b"PNG" in seen[0][1]


def test_least_loaded_keeps_busy_nodes_and_sorts_them_last(monkeypatch):
    """A busy node is still a candidate (it queues the gaze); shortest queue goes first."""
    from iris import percept
    import httpx
    depth = {"http://a:8000": 5, "http://b:8000": 0, "http://c:8000": None}

    class R:
        def __init__(self, url): self.url = url; self.status_code = 200
        def json(self):
            d = depth[self.url]
            return {} if d is None else {"queue": {"sam3": d}}
    monkeypatch.setattr(httpx, "get", lambda url, timeout: R(url.removesuffix("/healthz")))
    assert percept._least_loaded(list(depth), "segment") == ["http://b:8000", "http://a:8000", "http://c:8000"]


def test_forward_returns_a_nodes_500_and_422_but_moves_on_from_502(monkeypatch):
    """500 = the model failed on this image (caller asks later), 422 = undecodable (caller
    stops): both are the node's answer. 502/503/504 = the node itself is not serving."""
    from iris import percept
    import httpx
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    monkeypatch.setattr(percept, "ready_urls", lambda: ["http://a:8000", "http://b:8000"])
    monkeypatch.setattr(percept, "_least_loaded", lambda urls, gaze: urls)
    monkeypatch.setattr(percept, "_url_alive", lambda url: True)
    monkeypatch.setattr(percept, "_mark_down", lambda url, why: None)

    class R:
        def __init__(self, code): self.status_code, self.content, self.headers = code, b"{}", {}
    for first, expect in ((500, ("a", 500)), (422, ("a", 422)), (502, ("b", 200))):
        seen = []
        monkeypatch.setattr(percept, "_rr", 0)                 # round-robin would start at b on later calls
        monkeypatch.setattr(httpx, "post", lambda url, **kw: seen.append(url) or R(first if "a:" in url else 200))
        status = percept.forward("pose", b"x", "multipart/form-data")[0]
        assert (seen[-1].split("//")[1][0], status) == expect


def test_a_missed_health_check_does_not_abandon_a_call_in_flight(monkeypatch):
    """A busy node that fails /healthz is still doing the call; only going offline on
    the tailnet abandons it (2026-10-14: missed checks under load threw work away)."""
    from iris import percept
    monkeypatch.setattr(percept, "refresh", lambda force=False: None)
    url = "http://10.0.0.1:8000"
    percept._nodes = {"n": {"url": url, "online": True, "ready": False, "error": "ReadTimeout"}}
    assert percept._url_alive(url)
    percept._nodes["n"]["online"] = False
    assert not percept._url_alive(url)


def test_a_node_online_but_failing_its_health_check_still_gets_the_call(monkeypatch):
    """2026-10-18: health checks time out in waves on a full upload link while the node
    is fine. No ready node but one online on the tailnet: try it, never a 503 unasked."""
    from iris import percept
    import httpx
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    monkeypatch.setattr(percept, "ready_urls", lambda: [])
    monkeypatch.setattr(percept, "online_urls", lambda: ["http://a:8000"])
    monkeypatch.setattr(percept, "_url_alive", lambda url: True)

    class R:
        status_code, content, headers = 200, b"{}", {}
    monkeypatch.setattr(httpx, "post", lambda url, **kw: R())
    assert percept.forward("pose", b"x", "multipart/form-data")[0] == 200
    monkeypatch.setattr(percept, "online_urls", lambda: [])
    assert percept.forward("pose", b"x", "multipart/form-data") is None


def test_least_loaded_keeps_a_node_whose_health_check_timed_out_last(monkeypatch):
    from iris import percept
    import httpx

    class R:
        status_code = 200
        def json(self): return {"queue": {"pose": 3}}

    def get(url, **kw):
        if "slow" in url:
            raise httpx.ReadTimeout("t")
        return R()
    monkeypatch.setattr(httpx, "get", get)
    assert percept._least_loaded(["http://slow:8000", "http://ok:8000"], "pose") == \
        ["http://ok:8000", "http://slow:8000"]


def test_healer_reallocates_a_relayed_or_failing_node_but_not_when_all_look_bad(monkeypatch):
    """2026-10-20: Iris asks Salad for a different machine when one stays bad; never
    when every node looks bad at once (that is the Mac's link)."""
    from iris import salad_heal
    monkeypatch.setattr(salad_heal.Healer, "_reallocate", lambda self, *a: None)
    monkeypatch.setattr(salad_heal.threading, "Thread",
                        lambda target, args, **kw: type("T", (), {"start": lambda s: target(*args)})())
    salad = {"group": "percept-j"}
    a, b = "percept-11111111-1111-1111-1111-111111111111", "percept-22222222-2222-2222-2222-222222222222"

    def run(nodes_at):
        h, hit = salad_heal.Healer("t"), None
        for i in range(200):                                     # 200 × 5 s = 16.7 min
            hit = h.observe(salad, nodes_at(i), now=1000.0 + 5 * i) or hit
        return hit

    ok = {"online": True, "ready": True, "relayed": False}
    sick = {"online": True, "ready": False, "relayed": False}
    relayed = {"online": True, "ready": True, "relayed": True}
    assert run(lambda i: {a: ok, b: ok}) is None
    assert run(lambda i: {a: ok, b: sick}) == b
    assert run(lambda i: {a: ok, b: relayed}) == b
    assert run(lambda i: {a: sick, b: sick}) is None             # every node at once
    assert run(lambda i: {a: ok, b: sick if i % 2 else ok}) is None   # 50% is the link, not the node
    assert salad_heal.Healer("t").observe(None, {b: sick}) is None    # no salad block: off
