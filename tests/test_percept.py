"""iris.percept — the relay to tailnet perception nodes. Pure pieces tested on canned
documents; the wire tested with a fake httpx. The promise every test guards: the
caller's bytes reach the node unchanged, and None means no node could take the gaze."""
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
    """Percept is enabled with the test's node settings."""
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: _spec())


def test_parse_peers_keeps_tagged_online_v4_and_drops_the_ghost():
    from iris import percept
    status = {"Peer": {
        "a": {"HostName": "percept-1", "TailscaleIPs": ["10.64.0.10", "fd7a::1"], "Online": False,
              "Tags": ["tag:percept"], "LastHandshake": "2000-01-01T01:00:00Z"},
        "b": {"HostName": "percept-1", "TailscaleIPs": ["10.64.0.11"], "Online": True,
              "Tags": ["tag:percept"], "LastHandshake": "2000-01-01T08:00:00Z"},
        "c": {"HostName": "forge-9", "TailscaleIPs": ["10.64.0.12"], "Online": True,
              "Tags": ["tag:forge"]},
        "d": {"HostName": "percept-2", "TailscaleIPs": ["fd7a::2"], "Online": True,
              "Tags": ["tag:percept"]},
    }}
    found = percept.parse_peers(status, tag="tag:percept", port=8000)
    assert list(found) == ["percept-1"]                       # forge excluded, v6-only excluded
    assert found["percept-1"]["url"] == "http://10.64.0.11:8000"   # the online one won
    assert "_hs" not in found["percept-1"]


def test_refresh_probes_only_online_peers_and_keeps_the_last_list_on_failure(monkeypatch):
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: _spec(refresh_s=0))
    doc = {"Peer": {
        "a": {"HostName": "p1", "TailscaleIPs": ["10.64.0.1"], "Online": True, "Tags": ["tag:percept"]},
        "b": {"HostName": "p2", "TailscaleIPs": ["10.64.0.2"], "Online": False, "Tags": ["tag:percept"]},
    }}
    probed = []
    monkeypatch.setattr(percept, "_status", lambda s: doc)
    monkeypatch.setattr(percept, "_probe", lambda url, timeout=3.0: (probed.append(url) or True, None))
    percept.refresh(force=True)
    assert probed == ["http://10.64.0.1:8000"]
    assert percept.ready_urls() == ["http://10.64.0.1:8000"]
    # tailscale hiccups → the roster stands
    monkeypatch.setattr(percept, "_status", lambda s: (_ for _ in ()).throw(RuntimeError("rc 1")))
    percept.refresh(force=True)
    assert percept.ready_urls() == ["http://10.64.0.1:8000"]


def test_local_gazes_are_plain_forwards_and_percept_routes_try_a_node_first(monkeypatch):
    """/segment /embed /see_pose ride the catch-all to irisd whatever percept is doing;
    /percept/* go to a node, and to irisd only when no node could take the gaze."""
    from iris import door, percept
    _nodes_mode(monkeypatch)
    # irisd "lives" on a port nothing listens on: a forwarded gaze comes back as the
    # door's own 503 backend_down — proof it took the irisd path and not a node
    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    seen = []
    answers = {"segment": (200, b'{"regions": [{"prompt": "dog"}]}', "application/json"),
               "embed": None}

    def fake_forward(gaze, body, content_type, kind="percept"):
        if kind != "percept":
            return None                                  # no node that runs only this gaze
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
    # percept route with no node: the gaze goes to irisd (dead here, so its 503)
    r = c.post("/percept/embed", data={"text": "hello"})
    assert seen[-1][0] == "embed"                          # the node was asked first
    assert r.status_code == 503 and r.json()["reason"] == "backend_down" and "irisd" in r.json()["detail"]
    # with the local models switched off there is nowhere left: 503 backend_down, never `busy`
    monkeypatch.setattr(door, "_load_at_boot", lambda: False)
    monkeypatch.setattr(percept, "snapshot", lambda: {"enabled": True, "ready": ["percept-1"], "nodes": {}, "age_s": 1.0})
    r = c.post("/percept/embed", data={"text": "hello"})
    assert r.status_code == 503 and r.json()["reason"] == "backend_down" and "percept-1" in r.json()["detail"]


def test_percept_route_returns_the_nodes_status_and_bytes_verbatim(monkeypatch):
    """A 4xx from the node is the node's answer, not something the door rewrites."""
    from iris import door, percept
    _nodes_mode(monkeypatch)
    monkeypatch.setattr(percept, "forward",
                        lambda gaze, body, ctype, kind="percept": (422, b'{"detail": "prompts required"}', "application/json"))
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/segment", files={"image": ("a.png", b"PNG")})
    assert r.status_code == 422 and r.json() == {"detail": "prompts required"}
    assert not any(h.lower().startswith("x-iris") for h in r.headers)


def test_percept_routes_503_when_percept_is_disabled(monkeypatch):
    from iris import door, percept
    monkeypatch.setattr(percept, "spec", lambda: None)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/pose", files={"image": ("a.png", b"x")})
    assert r.status_code == 503 and "disabled" in r.json()["detail"]


def test_with_no_node_up_percept_routes_go_to_irisd_and_depth_waits(monkeypatch):
    """No node can take a gaze (the shipped default on a machine with no nodes):
    /percept/segment, /percept/embed and /percept/pose reach irisd's /segment, /embed
    and /see_pose with the caller's bytes, and /percept/depth answers 503 because
    irisd has no depth model."""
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
        monkeypatch.setattr(door, "_mlx_base", lambda: f"http://127.0.0.1:{srv.server_address[1]}")
        monkeypatch.setattr(percept, "forward", lambda *a: None)      # no node could take it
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

    def fake_forward(gaze, body, content_type, kind="percept"):
        if kind != "percept":
            return None                                  # no node that runs only depth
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
    monkeypatch.setattr(percept, "ready_urls", lambda kind="percept": ["http://a:8000", "http://b:8000"])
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
    the tailnet abandons it."""
    from iris import percept
    monkeypatch.setattr(percept, "refresh", lambda force=False: None)
    url = "http://10.0.0.1:8000"
    percept._nodes = {"n": {"url": url, "online": True, "ready": False, "error": "ReadTimeout"}}
    assert percept._url_alive(url)
    percept._nodes["n"]["online"] = False
    assert not percept._url_alive(url)


def test_a_node_online_but_failing_its_health_check_still_gets_the_call(monkeypatch):
    """Health checks can time out on a full upload link while the node is fine.
    No ready node but one online on the tailnet: try it, never a 503 unasked."""
    from iris import percept
    import httpx
    monkeypatch.setattr(percept, "spec", lambda: _spec())
    monkeypatch.setattr(percept, "ready_urls", lambda kind="percept": [])
    monkeypatch.setattr(percept, "online_urls", lambda kind="percept": ["http://a:8000"])
    monkeypatch.setattr(percept, "_url_alive", lambda url: True)

    class R:
        status_code, content, headers = 200, b"{}", {}
    monkeypatch.setattr(httpx, "post", lambda url, **kw: R())
    assert percept.forward("pose", b"x", "multipart/form-data")[0] == 200
    monkeypatch.setattr(percept, "online_urls", lambda kind="percept": [])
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
    """Iris asks Salad for a different machine when one stays bad; never when every
    node looks bad at once (that indicates the local uplink)."""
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


def _two_sides(monkeypatch, local_status):
    """A stand-in for irisd answering `local_status`, and a node that always answers."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from iris import door, percept

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            payload = b'{"from": "irisd"}'
            self.send_response(local_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(door, "_mlx_base", lambda: f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(door, "_load_at_boot", lambda: True)
    monkeypatch.setattr(percept, "forward",
                        lambda *a: (200, b'{"from": "node"}', "application/json"))
    return srv


def test_a_capability_goes_to_the_side_it_prefers_and_depth_always_to_a_node(monkeypatch):
    from fastapi.testclient import TestClient
    from iris import config, door
    srv = _two_sides(monkeypatch, 200)
    try:
        c = TestClient(door.app)
        post = lambda g: c.post(f"/percept/{g}", files={"image": ("a.png", b"PNG")}).json()  # noqa: E731
        assert post("embed") == {"from": "node"}
        config.set_control_value("percept.prefer.embed", "local")
        assert post("embed") == {"from": "irisd"} and post("pose") == {"from": "node"}
        assert post("depth") == {"from": "node"}
    finally:
        config.set_control_value("percept.prefer.embed", None)
        srv.shutdown()


def test_preferring_this_machine_still_uses_a_node_when_this_machine_cannot(monkeypatch):
    from fastapi.testclient import TestClient
    from iris import config, door
    srv = _two_sides(monkeypatch, 503)
    try:
        config.set_control_value("percept.prefer.pose", "local")
        r = TestClient(door.app).post("/percept/pose", files={"image": ("a.png", b"PNG")})
        assert r.status_code == 200 and r.json() == {"from": "node"}
    finally:
        config.set_control_value("percept.prefer.pose", None)
        srv.shutdown()


def test_embed8b_hostnames_form_their_own_kind_and_never_take_percept_gazes(monkeypatch):
    """An 8B-embedder node shares the percept tag; its hostname prefix keeps percept gazes
    off it, keeps it out of the percept healer, and makes it the only kind="embed8b" target."""
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: _spec(refresh_s=0))
    doc = {"Peer": {
        "a": {"HostName": "percept-aaa", "Tags": ["tag:percept"], "TailscaleIPs": ["100.0.0.1"], "Online": True, "CurAddr": "x"},
        "b": {"HostName": "embed8b-bbb", "Tags": ["tag:percept"], "TailscaleIPs": ["100.0.0.2"], "Online": True, "CurAddr": "x"}}}
    monkeypatch.setattr(percept, "_status", lambda s: doc)
    monkeypatch.setattr(percept, "_probe", lambda url, timeout=3.0: (True, None))
    seen = {}
    monkeypatch.setattr(percept._healer, "observe", lambda salad, nodes: seen.update(nodes))
    percept.refresh(force=True)
    assert percept.ready_urls() == ["http://100.0.0.1:8000"]
    assert percept.ready_urls("embed8b") == ["http://100.0.0.2:8000"]
    assert list(seen) == ["percept-aaa"]
    snap = percept.snapshot()
    assert snap["ready"] == ["percept-aaa"] and snap["embed8bReady"] == ["embed8b-bbb"]
    assert snap["nodes"]["embed8b-bbb"]["kind"] == "embed8b"


def test_embed_8b_route_tries_an_8b_node_first_then_this_machine(monkeypatch):
    from iris import door, percept
    _nodes_mode(monkeypatch)
    calls = []

    def fake_forward(gaze, body, ctype, kind="percept"):
        calls.append((gaze, kind, body))
        return (200, b'{"dim": 4096}', "application/json")

    monkeypatch.setattr(percept, "forward", fake_forward)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    r = c.post("/percept/embed-8b", data={"text": "a lighthouse"})
    assert r.status_code == 200 and r.json() == {"dim": 4096}
    assert calls and calls[0][:2] == ("embed", "embed8b") and b"lighthouse" in calls[0][2]

    local = []

    async def fake_sidecar(name, request):
        local.append(name)
        return door.Response(content=b'{"local": true}', media_type="application/json")

    monkeypatch.setattr(percept, "forward", lambda *a, **k: None)
    monkeypatch.setattr(door, "_vector_sidecar", fake_sidecar)
    r = c.post("/percept/embed-8b", data={"text": "a lighthouse"})
    assert r.json() == {"local": True} and local == ["embed8b"]


def test_static_8b_node_joins_as_embed8b_and_stays_out_of_the_healer(monkeypatch):
    from iris import percept
    monkeypatch.setattr(percept, "_status", lambda s: {})
    monkeypatch.setattr(percept, "parse_peers", lambda status, tag, port: {})
    monkeypatch.setattr(percept, "_probe", lambda url: (True, None))
    seen = []
    monkeypatch.setattr(percept._healer, "observe", lambda salad, found: seen.append(dict(found)))
    percept._refresh({"static_nodes": {"embed8b-gpu-box": "http://10.0.0.5:8000/"}})
    snap = percept.snapshot()
    assert snap["embed8bReady"] == ["embed8b-gpu-box"]
    assert snap["ready"] == []
    assert percept.ready_urls("embed8b") == ["http://10.0.0.5:8000"]
    assert seen == [{}]


def test_least_loaded_counts_this_doors_open_calls(monkeypatch):
    from iris import percept

    class R:
        status_code = 200
        def json(self):
            return {"queue": {"embed": 0}}
    monkeypatch.setattr(percept.httpx, "get", lambda url, timeout: R())
    monkeypatch.setattr(percept, "_inflight", {"http://salad:8000": 2})
    assert percept._least_loaded(["http://salad:8000", "http://lan:8010"], "embed") == \
        ["http://lan:8010", "http://salad:8000"]


def test_forward_keeps_bodies_too_big_for_salad_on_fixed_nodes(monkeypatch):
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: {"timeout_s": 5})
    monkeypatch.setattr(percept, "_auth", lambda s: None)
    monkeypatch.setattr(percept, "ready_urls", lambda kind: ["http://salad:8000", "http://lan:8010"])
    monkeypatch.setattr(percept, "online_urls", lambda kind: [])
    monkeypatch.setattr(percept, "_least_loaded", lambda urls, gaze: urls)
    monkeypatch.setattr(percept, "_static_urls", lambda: {"http://lan:8010"})
    monkeypatch.setattr(percept, "SALAD_MAX_BODY", 10)
    tried = []

    class R:
        status_code = 200
        content = b"{}"
        headers = {"content-type": "application/json"}
    def post(url, alive, **kw):
        tried.append(url)
        return R()
    monkeypatch.setattr(percept, "watched_post", post)
    percept.forward("embed", b"x" * 11, "image/png", "embed8b")
    assert tried == ["http://lan:8010/embed"]
    tried.clear()
    monkeypatch.setattr(percept, "_rr", 0)        # start the rotation at the Salad node
    percept.forward("embed", b"x" * 5, "image/png", "embed8b")
    assert tried == ["http://salad:8000/embed"]
    assert percept._inflight.get("http://salad:8000", 0) == 0


def test_a_node_named_for_one_gaze_gets_only_that_gaze_and_comes_first(monkeypatch):
    from iris import door, percept
    assert percept.kind_of("depth-cpu-box", {}) == "depth"
    assert percept.kind_of("pose-cpu-box", {}) == "pose"
    assert percept.kind_of("embed8b-gpu-box", {}) == "embed8b"
    assert percept.kind_of("salad-percept-1", {}) == "percept"
    _nodes_mode(monkeypatch)
    kinds = []

    def fake_forward(gaze, body, content_type, kind="percept"):
        kinds.append(kind)
        return 200, b'{"from": "%s"}' % kind.encode(), "application/json"

    monkeypatch.setattr(percept, "forward", fake_forward)
    from fastapi.testclient import TestClient
    r = TestClient(door.app).post("/percept/depth", files={"image": ("a.png", b"PNG")})
    assert r.json() == {"from": "depth"} and kinds == ["depth"]


def test_a_video_goes_to_an_8b_node_and_nowhere_else(monkeypatch):
    from iris import door, percept
    _nodes_mode(monkeypatch)
    calls = []

    def fake_forward(gaze, body, content_type, kind="percept"):
        calls.append((gaze, kind))
        return answer
    monkeypatch.setattr(percept, "forward", fake_forward)
    from fastapi.testclient import TestClient
    c = TestClient(door.app)
    answer = (200, b'{"dim": 4096}', "application/json")
    r = c.post("/percept/video-embed", files={"video": ("a.mp4", b"MP4")})
    assert r.json() == {"dim": 4096} and calls == [("embed-video", "embed8b")]
    answer = None                                    # no 8B node: no other model stands in
    r = c.post("/percept/video-embed", files={"video": ("a.mp4", b"MP4")})
    assert r.status_code == 503 and r.json()["reason"] == "backend_down"
