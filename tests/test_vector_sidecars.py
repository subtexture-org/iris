"""The image-vector sidecars (embed8b, siglip2, iqa): the shared frame's answers and
errors with a stand-in model, and the door's three relays against a fake server."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
       b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99"
       b"=\x1d\x00\x00\x00\x00IEND\xaeB`\x82")


def _client(load, compute):
    from iris import vecserver
    s = {"model": "test/model", "host": "127.0.0.1", "port": 1}
    app = vecserver.make_app("testvec", "/embed", s, {"model": "test/model", "provider": "local"},
                             load, compute)
    c = TestClient(app)
    for _ in range(200):
        h = c.get("/health").json()
        if h["loaded"] or h["error"]:
            break
        time.sleep(0.01)
    return c


def _compute(state, image_path, text):
    from iris import vecserver
    if text == "both-refused" and image_path:
        raise vecserver.BadInput("send one")
    if text == "boom":
        raise RuntimeError("model fell over")
    if image_path:
        vecserver.open_image(image_path)
    return {"vector": [1.0, 0.0], "dim": 2, "state": state, "had_image": bool(image_path), "text": text}


def test_answer_carries_the_model_and_the_timings():
    c = _client(lambda: "S", _compute)
    assert c.get("/health").json() == {"ok": True, "role": "testvec", "model": "test/model",
                                       "loaded": True, "error": None}
    r = c.post("/embed", files={"image": ("a.png", PNG, "image/png")}, data={"text": "hi"})
    body = r.json()
    assert r.status_code == 200
    assert body["vector"] == [1.0, 0.0] and body["state"] == "S" and body["had_image"] and body["text"] == "hi"
    assert body["model"] == "test/model" and body["provider"] == "local"
    assert body["queued_seconds"] >= 0 and body["elapsed_seconds"] >= 0
    assert c.post("/embed", data={"text": "only text"}).json()["had_image"] is False


def test_each_kind_of_failure_has_its_own_status():
    c = _client(lambda: "S", _compute)
    assert c.post("/embed").status_code == 400                                   # nothing sent
    assert c.post("/embed", files={"image": ("a.png", PNG)}, data={"text": "both-refused"}).status_code == 400
    r = c.post("/embed", files={"image": ("a.png", b"not an image")})
    assert r.status_code == 422 and "could not be decoded" in r.json()["detail"]
    assert c.post("/embed", data={"text": "boom"}).status_code == 500


def test_a_model_that_failed_to_load_answers_503_and_says_why():
    def load():
        raise OSError("no weights")
    c = _client(load, _compute)
    h = c.get("/health").json()
    assert h["ok"] is False and h["error"] == "OSError: no weights"
    r = c.post("/embed", data={"text": "x"})
    assert r.status_code == 503 and "no weights" in r.json()["detail"]


def test_siglip2_refuses_image_and_text_together():
    pytest.importorskip("torch")
    from iris import siglip2, vecserver
    with pytest.raises(vecserver.BadInput):
        siglip2._compute((None, None, "cpu"), "/x.png", "a dog")


def test_iqa_takes_an_image_only():
    pytest.importorskip("torch")
    from iris import iqa, vecserver
    with pytest.raises(vecserver.BadInput):
        iqa._compute((None, {}, 1024), None, "a dog")
    with pytest.raises(vecserver.BadInput):
        iqa._compute((None, {}, 1024), "/x.png", "a dog")


def test_embed8b_needs_weights_named(monkeypatch):
    from iris import config, embed8b
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None:
                        {"enabled": True} if k == ("embed8b",) else real(*k, default=default))
    assert "embed8b.weights" in embed8b.config_error()
    monkeypatch.setattr(config, "get", lambda *k, default=None:
                        {"enabled": True, "weights": "~/w"} if k == ("embed8b",) else real(*k, default=default))
    assert embed8b.config_error() is None
    s = embed8b.settings()
    assert s["port"] == 7509 and s["model"] == "Qwen/Qwen3-VL-Embedding-8B" and not s["weights"].startswith("~")


def test_door_relays_each_route_to_its_own_sidecar(monkeypatch):
    """A fake sidecar: the door hands the multipart body over unchanged on the sidecar's
    own path and returns the status and body it got, a 422 included."""
    seen = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else self.rfile.read1(65536)   # the door streams
            seen.append((self.path, self.headers.get("content-type"), body))
            bad = b"BROKEN" in body
            payload = json.dumps({"detail": "bad image"} if bad else {"vector": [0.5], "dim": 1}).encode()
            self.send_response(422 if bad else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        from iris import door, embed8b, iqa, siglip2
        on = {"enabled": True, "host": "127.0.0.1", "port": srv.server_address[1]}
        for mod in (embed8b, siglip2, iqa):
            monkeypatch.setattr(mod, "settings", lambda: on)
        c = TestClient(door.app)
        for route, path in (("/percept/embed-8b", "/embed"), ("/percept/siglip2", "/embed"),
                            ("/percept/iqa", "/iqa")):
            r = c.post(route, files={"image": ("a.png", b"PNGBYTES", "image/png")}, data={"text": "hi"})
            assert r.status_code == 200 and r.json() == {"vector": [0.5], "dim": 1}, route
            got_path, ctype, body = seen[-1]
            assert got_path == path and ctype.startswith("multipart/form-data"), route
            assert b"PNGBYTES" in body and b'name="text"' in body, route
            r = c.post(route, files={"image": ("a.png", b"BROKEN", "image/png")})
            assert r.status_code == 422 and r.json() == {"detail": "bad image"}, route
    finally:
        srv.shutdown()


def test_capabilities_name_the_three_routes_when_enabled(monkeypatch):
    from iris import config, door
    real = config.get
    over = {("local_models_load_at_boot",): False, ("render", "url"): "", ("phala",): {"enabled": False},
            ("iqa",): {"enabled": True, "url": "http://127.0.0.1:7511"},
            ("siglip2",): {"enabled": True, "url": "http://127.0.0.1:7510"},
            ("embed8b",): {"enabled": True, "url": "http://127.0.0.1:7509", "weights": "/w"}}
    monkeypatch.setattr(config, "get", lambda *k, default=None: over.get(k, real(*k, default=default)))
    caps = door._configured_capabilities()
    assert {"percept/embed-8b", "percept/siglip2", "percept/iqa"} <= set(caps)


def test_staged_source_links_the_files_and_ties_the_output_head(tmp_path):
    from iris import embed8b
    snap, stage = tmp_path / "snap", tmp_path / "stage"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"model_type": "qwen3_vl", "text_config": {"hidden_size": 8}}))
    (snap / "model.safetensors").write_bytes(b"w")
    embed8b.stage_source(str(snap), str(stage))
    cfg = json.loads((stage / "config.json").read_text())
    assert cfg["tie_word_embeddings"] is True and cfg["text_config"]["tie_word_embeddings"] is True
    assert (stage / "model.safetensors").is_symlink() and (stage / "model.safetensors").read_bytes() == b"w"
    assert "tie_word_embeddings" not in json.loads((snap / "config.json").read_text())   # the download is untouched
