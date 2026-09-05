"""iris.phala — caption/VL on Phala, on its own routes, never the Mac. Wire faked."""
import pytest


def _spec(**over):
    s = {"enabled": True, "base_url": "https://inference.phala.com/v1", "api_key_file": "/nonexistent",
         "model": "qwen/qwen3.8-27b", "aci_verified": True, "timeout_s": 5}
    s.update(over)
    return s


class _Resp:
    def __init__(self, status, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def _phala_answers(monkeypatch, text, *, capture=None):
    from iris import phala
    import httpx
    monkeypatch.setattr(phala, "spec", lambda: _spec())
    monkeypatch.setattr(phala, "_api_key", lambda s: "k-test")

    def fake_post(url, **kw):
        if capture is not None:
            capture.append((url, kw))
        return _Resp(200, {"id": "cmpl-1", "model": "qwen/qwen3.8-27b",
                           "choices": [{"message": {"role": "assistant", "content": text}}]})
    monkeypatch.setattr(httpx, "post", fake_post)


def test_complete_sends_the_snippets_body_with_a_capped_jpeg(monkeypatch):
    from iris import phala
    import io, base64
    from PIL import Image
    seen = []
    _phala_answers(monkeypatch, "  a green woman and a dragon  ", capture=seen)
    buf = io.BytesIO(); Image.new("RGB", (2000, 1200), "red").save(buf, format="PNG")
    out = phala.vl(buf.getvalue(), "describe", "a.png")
    assert out == {"text": "a green woman and a dragon", "model": "qwen/qwen3.8-27b", "provider": "phala"}
    url, kw = seen[0]
    assert url == "https://inference.phala.com/v1/chat/completions"
    body = kw["json"]
    assert body["model"] == "qwen/qwen3.8-27b"
    assert body["provider"] == {"aci_verified": True}                    # the snippet's extra_body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}   # or Qwen reasons for minutes
    assert body["temperature"] == 0.7 and body["top_p"] == 0.8            # Qwen's non-thinking defaults
    assert kw["headers"]["Authorization"] == "Bearer k-test"
    content = body["messages"][0]["content"]
    assert content[0]["type"] == "image_url" and content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    sent = Image.open(io.BytesIO(base64.b64decode(content[0]["image_url"]["url"].split(",", 1)[1])))
    assert max(sent.size) == 1536 and sent.format == "JPEG"             # re-encoded and capped before the wire
    assert content[1]["text"] == "describe"


def test_vl_returns_text_and_model(monkeypatch):
    from iris import phala
    _phala_answers(monkeypatch, "  a red cube  ")
    import io
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    assert phala.vl(buf.getvalue(), "what is this?", "a.png") == {"text": "a red cube", "model": "qwen/qwen3.8-27b", "provider": "phala"}


def test_errors_become_phala_error_with_status(monkeypatch):
    from iris import phala
    import httpx
    monkeypatch.setattr(phala, "spec", lambda: _spec())
    monkeypatch.setattr(phala, "_api_key", lambda s: "k-test")
    monkeypatch.setattr(httpx, "post", lambda url, **kw: _Resp(429, text="slow down"))
    with pytest.raises(phala.PhalaError) as ex:
        phala.complete("hi")
    assert ex.value.status == 429
    monkeypatch.setattr(phala, "_api_key", lambda s: None)
    with pytest.raises(phala.PhalaError) as ex:
        phala.complete("hi")
    assert "no Phala API key" in str(ex.value)


def test_percept_caption_one_prompt_or_many_never_irisd_and_503_when_down(monkeypatch):
    from iris import door, phala
    from fastapi.testclient import TestClient
    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    calls = []
    monkeypatch.setattr(phala, "vl", lambda png, prompt, name, **kw: (calls.append(prompt) or {"text": f"A:{prompt}", "model": "m", "provider": "phala"}))
    c = TestClient(door.app)
    r = c.post("/percept/caption", data={"prompt": "what?"}, files={"image": ("a.png", b"PNG")})
    assert r.status_code == 200 and r.json()["text"] == "A:what?"
    r = c.post("/percept/caption", data={"prompts": '["one", "two"]'}, files={"image": ("a.png", b"PNG")})
    assert r.json()["answers"] == [{"prompt": "one", "text": "A:one"}, {"prompt": "two", "text": "A:two"}]
    assert calls == ["what?", "one", "two"]
    assert c.post("/percept/caption", files={"image": ("a.png", b"PNG")}).status_code == 400
    assert c.post("/percept/caption", data={"prompts": "not json"}, files={"image": ("a.png", b"PNG")}).status_code == 400
    # the local /see still goes to irisd (dead here → 503 naming irisd), untouched by any of this
    r = c.post("/see", files={"image": ("a.png", b"PNG")})
    assert r.status_code == 503 and "irisd" in r.json()["detail"]
    def boom(*a, **k):
        raise phala.PhalaError("phala HTTP 502: bad", status=502)
    monkeypatch.setattr(phala, "vl", boom)
    r = c.post("/percept/caption", data={"prompt": "x"}, files={"image": ("a.png", b"PNG")})
    assert r.status_code == 503 and r.json()["unavailable"] == "phala" and r.json()["reason"] == "backend_down"
