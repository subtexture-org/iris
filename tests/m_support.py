"""Shared helpers for the model-process tests (tests/test_m_*.py). No model is loaded."""
import contextlib
import os


@contextlib.contextmanager
def iris_config(tmp_path, text: str = ""):
    """Run with `text` as the only override on top of the packaged default, and a fresh
    Eye singleton. Restores both on exit."""
    from iris import config, server
    path = tmp_path / "iris-test.yml"
    path.write_text(text)
    before = os.environ.get("IRIS_CONFIG")
    os.environ["IRIS_CONFIG"] = str(path)
    config.reload()
    saved_eye, server._EYE = server._EYE, None
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("IRIS_CONFIG", None)
        else:
            os.environ["IRIS_CONFIG"] = before
        config.reload()
        server._EYE = saved_eye


def png_bytes(size=(4, 4)) -> bytes:
    """A real, tiny PNG."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


class FakeUpstream:
    """Stands in for neoforge_proxy._request: records every call and answers a render
    with one PNG. Install with monkeypatch.setattr(neoforge_proxy, "_request", fake)."""

    def __init__(self, status: int = 200, body: bytes | None = None, options: dict | None = None):
        import base64
        import json
        self.calls: list[dict] = []
        self.status = status
        self.options = options
        self.body = body if body is not None else json.dumps({
            "images": [base64.b64encode(png_bytes()).decode()],
            "info": json.dumps({"seed": 7, "steps": 8, "width": 4, "height": 4,
                                "sd_model_name": "fake-model"}),
        }).encode()

    def __call__(self, upstream_path, *, method="GET", body=None, headers=None, timeout=None):
        import json
        self.calls.append({"path": upstream_path.strip("/"), "method": method,
                           "json": json.loads(body) if body else None, "timeout": timeout})
        if upstream_path.strip("/") == "sdapi/v1/options":
            if self.options is None:
                return 404, b"{}", "application/json"
            return 200, json.dumps(self.options).encode(), "application/json"
        return self.status, self.body, "application/json"

    @property
    def posts(self) -> list[dict]:
        return [c for c in self.calls if c["method"] == "POST"]


def fresh_proxy(monkeypatch, fake=None, max_in_flight: int = 2):
    """neoforge_proxy with clean admission state and recipe cache, and `fake` (if given)
    in place of the one socket."""
    import threading
    from iris import neoforge_proxy as np_
    monkeypatch.setattr(np_, "_RENDER_MAX_IN_FLIGHT", max_in_flight)
    monkeypatch.setattr(np_, "_render_in_flight", threading.BoundedSemaphore(max_in_flight))
    monkeypatch.setattr(np_, "_in_flight_n", 0)
    monkeypatch.setattr(np_, "_slot_claims", {})
    monkeypatch.setattr(np_, "_recipe_cache", None)
    monkeypatch.setattr(np_, "_recipe_read_at", 0.0)
    if fake is not None:
        monkeypatch.setattr(np_, "_request", fake)
    return np_
