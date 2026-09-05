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
    # and the MLX gazes are NOT explicit routes here — they ride the catch-all forward.
    # (/segment, /embed, /see_pose ARE explicit since 2026-09-04: they try a tailnet
    # percept node first and forward to irisd otherwise — tests/test_percept.py.)
    for gaze in ("/see", "/see_embed", "/generate_text", "/run"):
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
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["role"] == "door"
    assert body["mlx"]["up"] is False
    assert body["mlx"]["busy"] is False
    assert set(body["ready"]) == {"sam3", "vl", "embed", "text"}
    assert not any(body["ready"].values())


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


def test_keeper_respawns_after_two_misses_and_honours_the_cooldown():
    """The door's keeper (2026-09-05): a sibling seen down twice in a row is
    respawned; a flapping one is respawned at most once per cooldown; a hit resets."""
    from iris.door import _Keeper
    k = _Keeper("irisd", strikes=2, cooldown_s=120)
    assert k.observe(True, 0) is False
    assert k.observe(False, 15) is False          # one miss: not yet
    assert k.observe(False, 30) is True           # two: respawn
    assert k.observe(False, 45) is False          # still down, inside cooldown
    assert k.observe(False, 60) is False
    assert k.observe(False, 151) is True          # cooldown over, still down: again
    assert k.observe(True, 166) is False          # back: counters reset
    assert k.observe(False, 181) is False         # a single miss after recovery is not a respawn
