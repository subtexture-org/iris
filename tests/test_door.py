"""The door (iris, :1215) — proves the split's contract WITHOUT a model or an irisd.

What must hold:
  * the render lane is served by the door itself (/render, /upscale, /neoforge/*);
  * every gaze is forwarded — and when irisd is not there, the caller gets the
    bounce contract (503, Retry-After, an explicit `reason`), never a hang;
  * /health answers in milliseconds with irisd reported as a FIELD, not a dependency;
  * importing the door loads no model (Eye stays a bag of names).
"""
from fastapi.testclient import TestClient


def _door(monkeypatch, port: int):
    """A door whose irisd is a port nobody listens on — the 'irisd down' case."""
    monkeypatch.setenv("IRIS_CONFIG", "")
    from iris import config, door
    config.reload()
    monkeypatch.setattr(door, "_mlx_port", lambda: port)
    door._last_mlx.clear()
    door._last_mlx_at = None
    return door


def test_door_serves_the_render_lane_itself(monkeypatch):
    door = _door(monkeypatch, 1)
    paths = {getattr(r, "path", None) for r in door.app.routes}
    for expected in ("/render", "/upscale", "/health", "/neoforge/internal/ping",
                     "/neoforge/sdapi/v1/sd-models", "/neoforge/sdapi/v1/loras"):
        assert expected in paths, f"door must serve {expected} itself"
    # and the gazes are NOT explicit routes here — they ride the catch-all forward.
    # (The Salad perception nodes have their OWN routes, /percept/* — tests/test_percept.py.)
    for gaze in ("/see", "/see_embed", "/embed", "/segment", "/see_pose", "/generate_text", "/run"):
        assert gaze not in paths, f"{gaze} must be forwarded, not served, by the door"
    assert "/{path:path}" in paths


def test_door_imports_no_model(monkeypatch):
    door = _door(monkeypatch, 1)
    from iris import server
    e = server.eye()
    assert e._resident is None and e._embed is None and e._text_llm is None and e._sam3 is None


def test_health_reports_irisd_as_a_field_when_down(monkeypatch):
    door = _door(monkeypatch, 1)          # port 1: connect refused, instantly
    client = TestClient(door.app)
    r = client.get("/health")
    assert r.status_code == 200                    # the door itself answers; the BODY says red
    body = r.json()
    assert body["ok"] is False                     # a door with no model server is not ok
    assert "irisd" in body["down"] and body["alarm"]
    assert body["role"] == "door"
    assert body["mlx"]["up"] is False
    assert body["mlx"]["busy"] is False
    assert set(body["ready"]) == {"sam3", "vl", "embed", "text"}
    assert not any(body["ready"].values())


def test_health_is_red_while_a_model_is_not_ready(monkeypatch):
    """Listening is not serving: irisd up with one model still loading → ok false."""
    door = _door(monkeypatch, 1)
    import httpx
    class _R:
        status_code = 200
        def json(self): return {"ok": True, "ready": {"sam3": True, "vl": False, "embed": True, "text": True}}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _R())
    body = TestClient(door.app).get("/health").json()
    assert body["mlx"]["up"] is True
    assert body["ok"] is False and body["down"] == ["models"]
    class _R2(_R):
        def json(self): return {"ok": True, "ready": {"sam3": True, "vl": True, "embed": True, "text": True}}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _R2())
    body = TestClient(door.app).get("/health").json()
    assert body["ok"] is True and "down" not in body


def test_gaze_bounces_when_irisd_is_down(monkeypatch):
    door = _door(monkeypatch, 1)
    client = TestClient(door.app)
    r = client.post("/see", files={"image": ("x.png", b"\x89PNG\r\n\x1a\n", "image/png")})
    assert r.status_code == 503
    assert r.headers.get("retry-after")
    body = r.json()
    assert body["unavailable"] == "model_server"
    assert body["reason"] == "backend_down"


def test_forward_relays_verbatim(monkeypatch):
    """A fake irisd: the door must pass status, content-type and Retry-After through
    untouched, and hand over the method, path, query and body it was given."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("content-length") or 0)
            seen.update(method="POST", path=self.path, body=self.rfile.read(n),
                        ctype=self.headers.get("content-type"),
                        worker_timeout=self.headers.get("x-worker-timeout"))
            payload = json.dumps({"unavailable": "see_model", "detail": "cold"}).encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "5")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):  # quiet
            pass

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        door = _door(monkeypatch, srv.server_address[1])
        client = TestClient(door.app)
        r = client.post("/generate_text?x=1", data={"prompt": "hi", "max_tokens": "8"},
                        headers={"X-Worker-Timeout": "30"})
        assert r.status_code == 503
        assert r.headers["retry-after"] == "5"
        assert r.json()["unavailable"] == "see_model"
        assert seen["method"] == "POST"
        assert seen["path"] == "/generate_text?x=1"
        assert seen["ctype"].startswith("application/x-www-form-urlencoded")
        assert b"prompt=hi" in seen["body"]
        assert seen["worker_timeout"] == "30"      # not a render-lane path: passes through, no 422
    finally:
        srv.shutdown()


def test_door_only_stop_leaves_irisd_and_arke(monkeypatch):
    """`iris stop --door-only` must touch ONE port: the door's."""
    door = _door(monkeypatch, 1)
    stopped = []
    monkeypatch.setattr(door, "_stop_port", lambda port, label, drain: stopped.append(label) or True)
    assert door._stop(door_only=True) is True
    assert stopped == ["iris"]


def test_full_stop_waits_on_arke_port(monkeypatch):
    """The 2026-09-03 outage: a full stop must gate on Arke's PORT, not just signal it."""
    door = _door(monkeypatch, 1)
    stopped = []
    monkeypatch.setattr(door, "_stop_port", lambda port, label, drain: stopped.append(label) or True)
    monkeypatch.setattr(door._mlx, "_managed_arke", lambda: ("http://127.0.0.1:1216", 1216))
    assert door._stop() is True
    assert stopped[0] == "iris" and stopped[-1] == "arke"


def test_render_503_carries_scope_and_verbatim_reason(monkeypatch):
    """Arke's word and scope must arrive at Horae untouched (2026-09-03 contract)."""
    from iris.eye import RenderUnavailableError
    from iris import server
    import asyncio
    exc = RenderUnavailableError("x"); exc.reason = "oversize"; exc.scope = "request"
    resp = asyncio.run(server._render_unavailable_handler(None, exc))
    import json
    body = json.loads(resp.body)
    assert body["reason"] == "oversize" and body["scope"] == "request"
    exc2 = RenderUnavailableError("y")
    body2 = json.loads(asyncio.run(server._render_unavailable_handler(None, exc2)).body)
    assert body2["reason"] == "backend_down" and body2["scope"] == "fleet"


def test_alarm_shouts_on_two_misses_repeats_every_minute_and_says_back():
    """Failures are loud, not healed (2026-09-05). The alarm never restarts anything;
    it crosses the strike line, shouts, repeats while down, and says when it is back."""
    from iris.door import _Alarm
    a = _Alarm(strikes=2, repeat_s=60)
    assert a.observe("irisd", True, 0) is None
    assert a.observe("irisd", False, 15) is None          # one miss: a blip
    assert a.observe("irisd", False, 30) == "down"        # two: shout
    assert a.down_now() == ["irisd"]
    assert "irisd DOWN since" in a.text()
    assert a.observe("irisd", False, 45) is None          # standing alarm, not due
    assert a.observe("irisd", False, 91) == "repeat"      # a minute later: shout again
    assert a.observe("irisd", True, 106) == "back"        # recovered: say so once
    assert a.down_now() == [] and a.text() == ""
    assert a.observe("irisd", False, 121) is None         # one miss after recovery: a blip again
    # two siblings are tracked apart
    assert a.observe("arke", False, 121) is None and a.observe("arke", False, 136) == "down"
    assert a.down_now() == ["arke"]
