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


@pytest.fixture(autouse=True)
def _no_ambient_config(monkeypatch):
    """Every test here decides its own backends.

    These tests read the same iris.yml the server does, so whatever is in
    ~/.config/iris/iris.yml leaks in: with vlm.local enabled on a developer's Mac the
    local backend answered first and a test asserting the Salad node got the request
    failed for no reason of its own (2026-09-18). Local is off unless a test turns it
    on; a test that wants a Salad or Phala leg still pins that itself.
    """
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: None)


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
    assert hdrs == {}                                   # nothing added to the answer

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
    assert hdrs == {}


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
    }

    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    monkeypatch.setattr(vlm, "forward", lambda body: (200, test_bytes, "application/json", test_hdrs))

    c = TestClient(door.app)
    r = c.post("/percept/vlm", content=b'{"prompt":"test"}', headers={"content-type": "application/json"})

    assert r.status_code == 200
    assert r.content == test_bytes
    assert not any(h.lower().startswith("x-iris") for h in r.headers)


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


def _local_spec(**over):
    d = {"enabled": True, "url": "http://127.0.0.1:1219", "max_in_flight": 1, "timeout_s": 5}
    d.update(over)
    return d


def test_local_mlx_is_tried_first_and_gets_the_exact_bytes(monkeypatch):
    import httpx
    from iris import vlm
    sent = {}

    class R:
        status_code = 200
        content = b'{"choices":[{"message":{"content":"a red circle"}}]}'
        headers = {"content-type": "application/json"}

    def fake_post(url, content=None, **kw):
        sent["url"], sent["body"], sent["auth"] = url, content, kw.get("auth")
        return R()

    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(vlm, "spec", lambda: (_ for _ in ()).throw(AssertionError("salad must not be consulted")))
    monkeypatch.setattr(httpx, "post", fake_post)
    body = b'{"model":"qwen/qwen3.8-27b","messages":[]}'
    status, content, ctype, hdrs = vlm.forward(body)
    assert status == 200 and content == R.content
    assert sent["url"] == "http://127.0.0.1:1219/v1/chat/completions"
    assert sent["body"] is body and sent["auth"] is None
    assert hdrs == {}


def test_local_mlx_not_running_falls_through_to_the_next_backend(monkeypatch):
    import httpx
    from iris import vlm, phala

    def refused(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(vlm, "spec", lambda: None)
    monkeypatch.setattr(httpx, "post", refused)
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    monkeypatch.setattr(phala, "forward", lambda body: (200, b'{"ok":1}', "application/json"))
    status, content, _, hdrs = vlm.forward(b"{}")
    assert status == 200 and hdrs == {}
    assert vlm.snapshot()["local"]["up"] is False


def test_local_mlx_busy_spills_without_calling_it(monkeypatch):
    import httpx
    from iris import vlm, phala
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(vlm, "spec", lambda: None)
    monkeypatch.setitem(vlm._local, "in_flight", 1)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("local is full")))
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    monkeypatch.setattr(phala, "forward", lambda body: (200, b"{}", "application/json"))
    assert vlm.forward(b"{}")[3] == {}


def test_vlm_local_builds_the_same_llama_server_line_as_salad():
    from iris import vlm_local

    s = {"host": "127.0.0.1", "port": 1219, "bin": "/opt/homebrew/bin/llama-server",
         "model": "/m/Qwen3.8-27B-UD-Q6_K.gguf", "mmproj": "/m/mmproj-F16.gguf",
         "ctx_size": 262144, "parallel": 1, "kv_type": "q8_0", "image_max_tokens": 1024,
         "temp": 0.6, "min_p": 0.05, "repeat_penalty": 1.05}
    a = vlm_local.argv(s)
    assert a[0] == "/opt/homebrew/bin/llama-server"
    assert a[a.index("--alias") + 1] == "qwen/qwen3.8-27b"          # the name every backend answers to
    assert a[a.index("--mmproj") + 1] == "/m/mmproj-F16.gguf"
    assert a[a.index("-c") + 1] == "262144" and a[a.index("-np") + 1] == "1"
    assert a[a.index("-ctk") + 1] == "q8_0" and a[a.index("-ctv") + 1] == "q8_0"
    assert a[a.index("--image-max-tokens") + 1] == "1024"
    assert "--jinja" in a and a[a.index("--temp") + 1] == "0.6"


def _roster(monkeypatch, names):
    from iris import vlm
    monkeypatch.setattr(vlm, "refresh", lambda force=False: None)
    monkeypatch.setattr(vlm, "_nodes", {n: {"url": f"http://{n}:8000", "online": True, "ready": True,
                                            "error": None, "in_flight": 0} for n in names})


def test_bonsai_nodes_are_kept_apart_from_vlm(monkeypatch):
    """/percept/vlm never sends to a Bonsai node; /percept/bonsai sends only to one."""
    from iris import vlm
    _roster(monkeypatch, ["salad-vlm-1", "salad-bonsai-abc"])
    assert vlm._candidate_nodes(2) == [("salad-vlm-1", "http://salad-vlm-1:8000")]
    assert vlm._bonsai_nodes(2) == [("salad-bonsai-abc", "http://salad-bonsai-abc:8000")]
    snap = vlm.snapshot()
    assert snap["ready"] == ["salad-vlm-1"] and snap["bonsai"] == ["salad-bonsai-abc"]


def test_bonsai_forward_sends_exact_bytes_and_never_falls_back(monkeypatch):
    from iris import vlm, phala
    import httpx
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(fallback_to_phala=True))
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    _roster(monkeypatch, ["salad-vlm-1", "salad-bonsai-abc"])
    posted = []
    monkeypatch.setattr(httpx, "post", lambda url, **kw: posted.append((url, kw)) or _MockResponse(200, b'{"ok":1}'))

    body = b'{"model":"prism-ml/ternary-bonsai-2-27b","messages":[]}'
    assert vlm.forward_bonsai(body) == (200, b'{"ok":1}', "application/json", {})
    assert [u for u, _ in posted] == ["http://salad-bonsai-abc:8000/v1/chat/completions"]
    assert posted[0][1]["content"] == body

    _roster(monkeypatch, ["salad-vlm-1"])                  # no Bonsai node: 503, not Phala or local
    with pytest.raises(vlm.VLMUnavailableError) as exc_info:
        vlm.forward_bonsai(body)
    assert exc_info.value.reason == "backend_down"


def test_door_percept_bonsai_is_a_passthrough(monkeypatch):
    from iris import door, vlm
    from fastapi.testclient import TestClient
    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    monkeypatch.setattr(vlm, "forward_bonsai", lambda body: (200, body[::-1], "application/json", {}))
    r = TestClient(door.app).post("/percept/bonsai", content=b'{"a":1}', headers={"content-type": "application/json"})
    assert r.status_code == 200 and r.content == b'}1:"a"{'
