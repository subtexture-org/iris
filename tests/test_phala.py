"""iris.phala — a straight forward to Phala's chat-completions API. Wire faked."""
import json

import pytest


def _spec(**over):
    s = {"enabled": True, "base_url": "https://inference.phala.com/v1", "api_key_file": "/nonexistent",
         "model": "qwen/qwen3.8-27b", "aci_verified": True, "timeout_s": 5}
    s.update(over)
    return s


class _Resp:
    def __init__(self, status, content=b"", ctype="application/json"):
        self.status_code, self.content, self.headers = status, content, {"content-type": ctype}


def test_forward_sends_the_bytes_as_they_arrived_and_returns_phala_as_it_answered(monkeypatch):
    from iris import phala
    import httpx
    monkeypatch.setattr(phala, "spec", lambda: _spec())
    monkeypatch.setattr(phala, "_api_key", lambda s: "k-test")
    seen = []
    answer = b'{"id":"cmpl-1","choices":[{"message":{"content":"  <think>x</think> a red cube  "}}]}'

    def fake_post(url, **kw):
        seen.append((url, kw))
        return _Resp(200, answer)
    monkeypatch.setattr(httpx, "post", fake_post)
    body = b'{"model":"whatever-the-caller-says","messages":[],"chat_template_kwargs":{"enable_thinking":false},"odd_field":1}'
    status, content, ctype = phala.forward(body)
    assert (status, content, ctype) == (200, answer, "application/json")      # Phala's answer, byte for byte
    url, kw = seen[0]
    assert url == "https://inference.phala.com/v1/chat/completions"
    assert kw["content"] == body                                              # the caller's bytes, byte for byte
    assert "json" not in kw                                                   # never re-serialised
    assert kw["headers"] == {"Authorization": "Bearer k-test", "Content-Type": "application/json"}


def test_phala_status_is_forwarded_not_raised(monkeypatch):
    from iris import phala
    import httpx
    monkeypatch.setattr(phala, "spec", lambda: _spec())
    monkeypatch.setattr(phala, "_api_key", lambda s: "k-test")
    monkeypatch.setattr(httpx, "post", lambda url, **kw: _Resp(429, b'{"error":"slow down"}'))
    assert phala.forward(b"{}")[:2] == (429, b'{"error":"slow down"}')


def test_unreachable_and_no_key_raise(monkeypatch):
    from iris import phala
    import httpx
    monkeypatch.setattr(phala, "spec", lambda: _spec())
    monkeypatch.setattr(phala, "_api_key", lambda s: "k-test")

    def boom(url, **kw):
        raise httpx.ConnectError("nope")
    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(phala.PhalaError):
        phala.forward(b"{}")
    monkeypatch.setattr(phala, "_api_key", lambda s: None)
    with pytest.raises(phala.PhalaError) as ex:
        phala.forward(b"{}")
    assert "no Phala API key" in str(ex.value)


def test_percept_vlm_forwards_body_never_irisd_and_503_when_unreachable(monkeypatch):
    from iris import door, phala, vlm
    from fastapi.testclient import TestClient
    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    # This test is about the Phala leg, so pin every other backend OFF and Phala ON.
    # Without this the result depends on whatever ~/.config/iris/iris.yml happens to
    # say: turning off the Phala fallback on this Mac failed the test from across the
    # machine, and the default config disables Phala so CI failed too (2026-09-18).
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    monkeypatch.setattr(vlm, "local_spec", lambda: None)
    monkeypatch.setattr(vlm, "spec", lambda: None)
    got = []

    def fake_forward(body):
        got.append(body)
        return 200, b'{"choices":[{"message":{"content":"a cube"}}]}', "application/json"
    monkeypatch.setattr(phala, "forward", fake_forward)
    c = TestClient(door.app)
    body = b'{"model":"qwen/qwen3.8-27b","messages":[{"role":"user","content":"hi"}],"provider":{"aci_verified":true}}'
    r = c.post("/percept/vlm", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 200 and r.content == b'{"choices":[{"message":{"content":"a cube"}}]}'
    assert got == [body]                                                      # untouched on the way in
    # Phala's own status comes back as-is
    monkeypatch.setattr(phala, "forward", lambda body: (400, b'{"error":"bad request"}', "application/json"))
    r = c.post("/percept/vlm", content=b"{}")
    assert r.status_code == 400 and r.json() == {"error": "bad request"}
    # the local /see still goes to irisd (dead here → 503 naming irisd), untouched by any of this
    r = c.post("/see", files={"image": ("a.png", b"PNG")})
    assert r.status_code == 503 and "irisd" in r.json()["detail"]

    def down(body):
        raise phala.PhalaError("phala unreachable: ConnectError")
    monkeypatch.setattr(phala, "forward", down)
    r = c.post("/percept/vlm", content=b"{}")
    assert r.status_code == 503 and r.json()["unavailable"] == "phala" and r.json()["reason"] == "backend_down"


def test_openapi_documents_vlm_as_a_json_body_with_example():
    from iris import door
    spec = door.app.openapi()
    rb = spec["paths"]["/percept/vlm"]["post"]["requestBody"]["content"]["application/json"]
    assert rb["example"]["provider"] == {"aci_verified": True}
    assert "chat_template_kwargs" in rb["example"]
