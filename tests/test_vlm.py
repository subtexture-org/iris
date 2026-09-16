"""tests for iris.vlm — Qwen 3.8 27B chat completions on Salad RTX 5090 nodes."""
import json
import pytest


def _vlm_spec(**over):
    s = {
        "enabled": True,
        "tag": "tag:vlm",
        "port": 8000,
        "api_auth": "iris:secret",
        "timeout_s": 10,
        "refresh_s": 60,
        "max_in_flight": 2,
        "fallback_to_phala": True,
    }
    s.update(over)
    return s


class _MockResponse:
    def __init__(self, status_code: int, content: bytes, headers: dict | None = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {"content-type": "application/json"}


def test_salad_vlm_forward_sends_exact_bytes_and_stamps_headers(monkeypatch):
    from iris import vlm
    import httpx

    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec())
    monkeypatch.setattr(
        vlm,
        "_candidate_nodes",
        lambda max_in_flight: [("salad-vlm-01", "http://100.64.0.50:8000")],
    )

    posted = []
    fake_reply = b'{"id":"chatcmpl-test","choices":[{"message":{"content":"A scenic forest"}}]}'

    def fake_post(url, **kw):
        posted.append((url, kw))
        return _MockResponse(200, fake_reply)

    monkeypatch.setattr(httpx, "post", fake_post)

    req_body = b'{"model":"qwen/qwen3.8-27b","messages":[{"role":"user","content":"look"}]}'
    status, content, ctype, hdrs = vlm.forward(req_body)

    assert status == 200
    assert content == fake_reply
    assert ctype == "application/json"
    assert hdrs["X-Iris-Backend"] == "salad-vlm-01"
    assert hdrs["X-Iris-Device"] == "NVIDIA GeForce RTX 5090"
    assert hdrs["X-Iris-Precision"] == "FP8"
    assert "X-Iris-Latency-Ms" in hdrs

    url, kw = posted[0]
    assert url == "http://100.64.0.50:8000/v1/chat/completions"
    assert kw["content"] == req_body
    assert "json" not in kw  # zero re-serialization
    assert kw["auth"] == ("iris", "secret")


def test_salad_vlm_falls_back_to_phala_when_fleet_dark(monkeypatch):
    from iris import vlm, phala

    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(fallback_to_phala=True))
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda max_in_flight: [])
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})

    phala_reply = b'{"choices":[{"message":{"content":"Phala answer"}}]}'
    monkeypatch.setattr(phala, "forward", lambda body: (200, phala_reply, "application/json"))

    req_body = b'{"model":"qwen/qwen3.8-27b"}'
    status, content, ctype, hdrs = vlm.forward(req_body)

    assert status == 200
    assert content == phala_reply
    assert hdrs["X-Iris-Backend"] == "phala"
    assert hdrs["X-Iris-Device"] == "cloud-tee"
    assert hdrs["X-Iris-Precision"] == "FP8"


def test_salad_vlm_raises_when_no_backend_and_no_fallback(monkeypatch):
    from iris import vlm, phala

    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(fallback_to_phala=False))
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda max_in_flight: [])
    monkeypatch.setattr(vlm, "snapshot", lambda: {"ready": []})
    monkeypatch.setattr(phala, "spec", lambda: None)

    with pytest.raises(vlm.VLMUnavailableError) as exc_info:
        vlm.forward(b"{}")
    assert exc_info.value.reason == "backend_down"


def test_door_percept_vlm_returns_headers_and_status(monkeypatch):
    from iris import door, vlm
    from fastapi.testclient import TestClient

    test_bytes = b'{"model":"qwen/qwen3.8-27b","choices":[{"message":{"content":"Hello"}}]}'
    test_hdrs = {
        "X-Iris-Backend": "salad-vlm-test",
        "X-Iris-Device": "NVIDIA GeForce RTX 5090",
        "X-Iris-Precision": "FP8",
        "X-Iris-Latency-Ms": "42",
    }

    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    monkeypatch.setattr(vlm, "forward", lambda body: (200, test_bytes, "application/json", test_hdrs))

    c = TestClient(door.app)
    r = c.post("/percept/vlm", content=b'{"prompt":"test"}', headers={"content-type": "application/json"})

    assert r.status_code == 200
    assert r.content == test_bytes
    assert r.headers["X-Iris-Backend"] == "salad-vlm-test"
    assert r.headers["X-Iris-Device"] == "NVIDIA GeForce RTX 5090"
    assert r.headers["X-Iris-Precision"] == "FP8"
    assert r.headers["X-Iris-Latency-Ms"] == "42"


def test_snapshot_lists_an_offline_node_without_crashing(monkeypatch):
    """A tag:vlm peer that is on the tailnet but offline must appear in the roster as
    online false, ready false — not raise. The roster is what /percept/health shows."""
    from iris import vlm
    monkeypatch.setattr(vlm, "_nodes", {})
    monkeypatch.setattr(vlm, "_nodes_at", 0.0)
    monkeypatch.setattr(vlm, "spec", lambda: {"enabled": True, "tag": "tag:vlm", "port": 8000, "bin": "x"})
    status = {"Peer": {"a": {"HostName": "salad-vlm-1", "TailscaleIPs": ["100.64.0.9"], "Online": False,
                             "Tags": ["tag:vlm"], "LastHandshake": "2026-09-16T00:00:00Z"}}}
    monkeypatch.setattr(vlm, "_status", lambda s: status)
    vlm.refresh(force=True)
    snap = vlm.snapshot()
    assert snap["nodes"]["salad-vlm-1"] == {"url": "http://100.64.0.9:8000", "online": False,
                                            "ready": False, "error": None, "in_flight": 0}
    assert snap["ready"] == []
