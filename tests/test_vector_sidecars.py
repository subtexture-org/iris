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
        from iris import door, embed8b, iqa, rerank, siglip2
        on = {"enabled": True, "host": "127.0.0.1", "port": srv.server_address[1]}
        for mod in (embed8b, siglip2, iqa, rerank):
            monkeypatch.setattr(mod, "settings", lambda: on)
        c = TestClient(door.app)
        for route, path in (("/percept/embed-8b", "/embed"), ("/percept/siglip2", "/embed"),
                            ("/percept/iqa", "/iqa"), ("/percept/rerank", "/rerank")):
            r = c.post(route, files={"image": ("a.png", b"PNGBYTES", "image/png")}, data={"text": "hi"})
            assert r.status_code == 200 and r.json() == {"vector": [0.5], "dim": 1}, route
            got_path, ctype, body = seen[-1]
            assert got_path == path and ctype.startswith("multipart/form-data"), route
            assert b"PNGBYTES" in body and b'name="text"' in body, route
            r = c.post(route, files={"image": ("a.png", b"BROKEN", "image/png")})
            assert r.status_code == 422 and r.json() == {"detail": "bad image"}, route
        r = c.post("/percept/video-embed", files={"video": ("a.mp4", b"MP4BYTES", "video/mp4")})
        assert r.status_code == 200 and seen[-1][0] == "/embed-video" and b"MP4BYTES" in seen[-1][2]
    finally:
        srv.shutdown()


def test_capabilities_name_the_three_routes_when_enabled(monkeypatch):
    from iris import config, door
    real = config.get
    over = {("local_models_load_at_boot",): False, ("render", "url"): "", ("phala",): {"enabled": False},
            ("iqa",): {"enabled": True, "url": "http://127.0.0.1:7511"},
            ("rerank",): {"enabled": True, "url": "http://127.0.0.1:7512"},
            ("siglip2",): {"enabled": True, "url": "http://127.0.0.1:7510"},
            ("embed8b",): {"enabled": True, "url": "http://127.0.0.1:7509", "weights": "/w"}}
    monkeypatch.setattr(config, "get", lambda *k, default=None: over.get(k, real(*k, default=default)))
    caps = door._configured_capabilities()
    assert {"percept/embed-8b", "percept/video-embed", "percept/siglip2", "percept/iqa",
            "percept/rerank"} <= set(caps)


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


# ── rerank ─────────────────────────────────────────────────────────────────────

def _rerank_client(monkeypatch, max_documents=3):
    from iris import rerank
    seen = {}

    def fake(state, query, qpath, dpaths, instruction, tokens, batch):
        from iris import vecserver
        for i, p in enumerate(dpaths):
            try:
                vecserver.open_image(p)
            except vecserver.Unreadable as e:
                raise vecserver.Unreadable(f"document {i}: {e}") from e
        seen.update(query=query, query_image=bool(qpath), n=len(dpaths), instruction=instruction,
                    tokens=tokens, batch=batch)
        return {"scores": [0.5] * len(dpaths), "n": len(dpaths)}
    monkeypatch.setattr(rerank, "_compute", fake)
    s = {"model": "test/reranker", "image_tokens": 512, "batch": 8, "max_documents": max_documents}
    c = TestClient(rerank.make_app(s, {"model": "test/reranker", "provider": "local"}, lambda: "S"))
    for _ in range(200):
        if c.get("/health").json()["loaded"]:
            break
        time.sleep(0.01)
    return c, seen


def test_rerank_scores_every_document_in_one_call(monkeypatch):
    c, seen = _rerank_client(monkeypatch)
    docs = [("document", (f"{i}.png", PNG, "image/png")) for i in range(3)]
    r = c.post("/rerank", data={"query": "a red bicycle"}, files=docs)
    assert r.status_code == 200
    assert r.json()["scores"] == [0.5, 0.5, 0.5] and r.json()["model"] == "test/reranker"
    assert seen == {"query": "a red bicycle", "query_image": False, "n": 3,
                    "instruction": "Retrieve images relevant to the user's query.", "tokens": 512, "batch": 8}
    r = c.post("/rerank", data={"instruction": "Find pictures like this one.", "max_image_tokens": "256"},
               files=[("query_image", ("q.png", PNG, "image/png"))] + docs[:1])
    assert r.status_code == 200 and seen["query_image"] and seen["query"] is None
    assert seen["instruction"] == "Find pictures like this one." and seen["tokens"] == 256 and seen["n"] == 1


def test_rerank_refuses_calls_it_cannot_score(monkeypatch):
    c, _ = _rerank_client(monkeypatch)
    doc = [("document", ("a.png", PNG, "image/png"))]
    assert c.post("/rerank", files=doc).status_code == 400                                # no query
    assert c.post("/rerank", data={"query": "x"}).status_code == 400                      # no documents
    assert c.post("/rerank", data={"query": "x", "document": "not a file"}).status_code == 400
    assert c.post("/rerank", data={"query": "x"}, files=doc * 4).status_code == 400       # over the limit
    assert c.post("/rerank", data={"query": "x", "max_image_tokens": "9999"}, files=doc).status_code == 400
    r = c.post("/rerank", data={"query": "x"},
               files=doc + [("document", ("b.png", b"not an image", "image/png"))])
    assert r.status_code == 422 and "document 1" in r.json()["detail"]


def test_rerank_fit_keeps_the_shape_within_the_token_budget():
    from PIL import Image
    from iris import rerank
    small = Image.new("RGB", (100, 80))
    assert rerank.fit(small, 512) is small
    big = rerank.fit(Image.new("RGB", (1664, 2048)), 512)
    assert big.size[0] * big.size[1] <= 512 * 32 * 32
    assert abs(big.size[0] / big.size[1] - 1664 / 2048) < 0.01


def test_embed8b_serves_videos_on_the_same_loaded_model(monkeypatch):
    from iris import embed8b, vecserver, video_embed
    s = {"model": "test/model", "host": "127.0.0.1", "port": 1, "fps": 1.0, "max_frames": 64,
         "total_pixels": 100}
    prov = {"model": "test/model", "provider": "local"}
    app = vecserver.make_app("embed8b", "/embed", s, prov, lambda: ("M", "P", "HF"), _compute)
    embed8b.add_video_route(app, s, prov)
    seen = []

    def fake(model, hf, path, text, fps, max_frames, total_pixels):
        seen.append((model, hf, text, fps, max_frames, total_pixels))
        if text == "bad":
            raise video_embed.Unreadable("no frames")
        return {"vector": [1.0], "dim": 1, "frames": 2, "input_tokens": 9, "elapsed_seconds": 0.1}
    monkeypatch.setattr(video_embed, "embed", fake)
    c = TestClient(app)
    for _ in range(200):
        if c.get("/health").json()["loaded"]:
            break
        time.sleep(0.01)
    r = c.post("/embed-video", files={"video": ("a.mp4", b"MP4")}, data={"max_frames": "8"})
    assert r.status_code == 200 and r.json()["dim"] == 1 and r.json()["provider"] == "local"
    assert seen[-1] == ("M", "HF", None, 1.0, 8, 100)          # the one model, the configured size
    assert c.post("/embed-video", files={"video": ("a.mp4", b"MP4")},
                  data={"text": "bad"}).status_code == 422
    assert c.post("/embed-video").status_code == 400
    assert c.post("/embed", data={"text": "hi"}).json()["state"] == ["M", "P", "HF"]
