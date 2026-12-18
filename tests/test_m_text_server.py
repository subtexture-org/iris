"""/compose and /generate_text through the local model server (vlm.local): honest
status codes, the configured model id, and credit to the model that wrote the prompt."""
import httpx
import pytest
from fastapi.testclient import TestClient

from m_support import iris_config

LOCAL = ("local_models_load_at_boot: false\n"
         "vlm:\n  local:\n    enabled: true\n    url: http://127.0.0.1:9\n"
         "    alias: acme/test-writer\n"
         "dummy_image: {dummy}\n")


@pytest.fixture
def client(tmp_path):
    from iris import server
    with iris_config(tmp_path, LOCAL.format(dummy=tmp_path / "dummy.png")):
        yield TestClient(server.app, raise_server_exceptions=False)


def _answer(monkeypatch, status=200, json_body=None, text=None, exc=None):
    seen = []

    def fake_post(url, json=None, timeout=None, **kw):
        seen.append({"url": url, "json": json})
        if exc is not None:
            raise exc
        req = httpx.Request("POST", url)
        if text is not None:
            return httpx.Response(status, text=text, request=req)
        return httpx.Response(status, json=json_body, request=req)

    monkeypatch.setattr(httpx, "post", fake_post)
    return seen


OK = {"choices": [{"message": {"content": " a rock on a shore "}}]}


def test_generate_text_uses_the_configured_model_id(client, monkeypatch):
    seen = _answer(monkeypatch, json_body=OK)
    r = client.post("/generate_text", data={"prompt": "hi"})
    assert r.status_code == 200 and r.json() == {"text": "a rock on a shore"}
    assert seen[0]["url"] == "http://127.0.0.1:9/v1/chat/completions"
    assert seen[0]["json"]["model"] == "acme/test-writer"


def test_compose_credits_the_model_that_wrote_the_prompt(client, monkeypatch):
    _answer(monkeypatch, json_body=OK)
    r = client.post("/compose", json={"must_have": "a rock"})
    assert r.status_code == 200
    body = r.json()
    assert body["prompt"] == "a rock on a shore"
    assert body["compose_model"] == "acme/test-writer"
    assert body["dims"] == [1024, 1536] and body["loras"] == []
    # naming the resident text model as compose_model does not change who wrote it
    from iris import server
    r = client.post(f"/compose?compose_model={server.eye().text_model}",
                    json={"must_have": "a rock"})
    assert r.json()["compose_model"] == "acme/test-writer"


@pytest.mark.parametrize("route,kwargs", [
    ("/generate_text", {"data": {"prompt": "hi"}}),
    ("/compose", {"json": {"must_have": "a rock"}}),
])
def test_upstream_down_is_503(client, monkeypatch, route, kwargs):
    _answer(monkeypatch, exc=httpx.ConnectError("connection refused"))
    r = client.post(route, **kwargs)
    assert r.status_code == 503, r.text
    assert r.headers["retry-after"] == "10"
    body = r.json()
    assert body["unavailable"] == "text_server" and body["reason"] == "backend_down"


def test_upstream_timeout_and_5xx_and_garbage_are_503(client, monkeypatch):
    _answer(monkeypatch, exc=httpx.ReadTimeout("slow"))
    assert client.post("/generate_text", data={"prompt": "hi"}).status_code == 503
    _answer(monkeypatch, status=500, text="boom")
    assert client.post("/generate_text", data={"prompt": "hi"}).status_code == 503
    _answer(monkeypatch, status=200, json_body={"unexpected": True})
    assert client.post("/generate_text", data={"prompt": "hi"}).status_code == 503


def test_upstream_bad_request_is_422_with_its_body(client, monkeypatch):
    _answer(monkeypatch, status=400, text='{"error": "context size exceeded"}')
    r = client.post("/generate_text", data={"prompt": "hi"})
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error"] == "text_request_rejected"
    assert body["upstream_status"] == 400
    assert "context size exceeded" in body["detail"]
