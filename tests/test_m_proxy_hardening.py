"""neoforge_proxy: a render cannot wait forever, a bad recipe cannot fail a render, a
bad upstream body cannot turn into a 500, and the documented defaults are the real ones."""
import base64
import json
import socket
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from m_support import FakeUpstream, fresh_proxy, iris_config, png_bytes

OK_BODY = json.dumps({"images": [base64.b64encode(png_bytes()).decode()],
                      "info": "{}"}).encode()


def test_documented_defaults_are_the_real_ones(tmp_path):
    import yaml
    from iris import config, neoforge_proxy as np_
    render = yaml.safe_load(
        (Path(config.__file__).parent / "iris.default.yml").read_text())["render"]
    assert render["max_in_flight"] == 1
    assert render["slot_max_age_s"] == 1200
    assert render["read_timeout_secs"] == 900
    with iris_config(tmp_path, ""):
        assert np_._slot_max_age() == 1200.0
        assert np_.render_read_timeout() == 900.0
    with iris_config(tmp_path, "render:\n  read_timeout_secs: 0\n"):
        assert np_.render_read_timeout() is None              # 0 = no limit


def test_a_render_is_sent_with_the_read_timeout_and_on_the_calling_thread(monkeypatch, tmp_path):
    from iris import neoforge_proxy as np_
    threads = []

    class Recording(FakeUpstream):
        def __call__(self, *a, **k):
            threads.append(threading.current_thread())
            return super().__call__(*a, **k)

    fake = Recording()
    fresh_proxy(monkeypatch, fake)
    with iris_config(tmp_path, "render:\n  read_timeout_secs: 123\n"):
        np_.submit_render("/sdapi/v1/txt2img", {"prompt": "a rock"})
    assert fake.posts[0]["timeout"] == 123.0
    assert all(t is threading.current_thread() for t in threads)   # no thread per render
    assert np_.admission_state()["current_in_flight"] == 0


def test_a_server_that_never_answers_gets_a_503_and_frees_its_slot(monkeypatch, tmp_path):
    """Accepts the connection, reads the request, says nothing."""
    from iris import door, neoforge_proxy as np_
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    held = []
    stop = threading.Event()

    def accept():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                held.append(srv.accept()[0])
            except OSError:
                pass

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    fresh_proxy(monkeypatch)
    # a recipe already in hand, so the only call to the silent server is the render
    monkeypatch.setattr(np_, "_recipe_cache", {"family": "fam", "t2i": {}, "i2i": {}})
    monkeypatch.setattr(np_, "_recipe_read_at", time.time())
    cfg = (f"render:\n  url: http://127.0.0.1:{srv.getsockname()[1]}\n"
           f"  read_timeout_secs: 0.4\ndummy_image: {tmp_path / 'dummy.png'}\n")
    try:
        with iris_config(tmp_path, cfg):
            before = threading.active_count()
            t0 = time.monotonic()
            r = TestClient(door.app).post("/render", json={"prompt": "a rock"})
            took = time.monotonic() - t0
        assert r.status_code == 503, r.text
        assert r.json()["reason"] == "backend_down"
        assert took < 5
        assert np_.admission_state()["current_in_flight"] == 0
        assert not [th for th in threading.enumerate() if th.name.startswith("neoforge-")]
        assert threading.active_count() <= before + 1      # the test client's portal, at most
    finally:
        stop.set()
        t.join(2)
        for c in held:
            c.close()
        srv.close()


@pytest.mark.parametrize("options_answer", [
    (200, b"\xff\xfe not json"),
    (200, b"[1, 2, 3]"),
    (200, b'{"forge_preset": "fam", "fam_t2i_step": "many"}'),
    (200, b'{"forge_preset": ["a"], "fam_t2i_step": 8}'),
    RuntimeError("anything at all"),
])
def test_a_bad_recipe_never_fails_a_render(monkeypatch, tmp_path, options_answer):
    from iris import door
    posts = []

    def fake(upstream_path, *, method="GET", body=None, headers=None, timeout=None):
        if upstream_path.strip("/") == "sdapi/v1/options":
            if isinstance(options_answer, Exception):
                raise options_answer
            return options_answer[0], options_answer[1], "application/json"
        posts.append(json.loads(body))
        return 200, OK_BODY, "application/json"

    fresh_proxy(monkeypatch, fake)
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        r = TestClient(door.app).post("/render", json={"prompt": "a rock", "steps": 4})
    assert r.status_code == 200, r.text
    assert posts == [{"prompt": "a rock", "steps": 4}]        # sent as the caller sent it


def test_a_non_utf8_error_body_is_still_the_right_error(monkeypatch):
    from iris.eye import RenderUnavailableError
    np_ = fresh_proxy(monkeypatch, lambda *a, **k: (502, b"\xff\xfe\xfa bad gateway", "text/html"))
    with pytest.raises(RenderUnavailableError) as ex:
        np_.submit_gpu_job("sdapi/v1/txt2img", {"prompt": "a rock"})
    assert ex.value.reason == "backend_down"
    np_ = fresh_proxy(monkeypatch, lambda *a, **k: (400, b"\xff\xfe\xfa nope", "text/html"))
    from iris.eye import RenderRequestRejectedError
    with pytest.raises(RenderRequestRejectedError) as ex:
        np_.submit_gpu_job("sdapi/v1/txt2img", {"prompt": "a rock"})
    assert ex.value.upstream_status == 400
    assert np_.admission_state()["current_in_flight"] == 0


def test_a_200_that_is_not_json_is_the_backends_fault(monkeypatch):
    from iris.eye import RenderUnavailableError
    np_ = fresh_proxy(monkeypatch, lambda *a, **k: (200, b"<html>hello</html>", "text/html"))
    with pytest.raises(RenderUnavailableError):
        np_.submit_gpu_job("sdapi/v1/txt2img", {"prompt": "a rock"})


def test_the_upstreams_reason_and_scope_still_ride_through(monkeypatch):
    from iris.eye import RenderUnavailableError
    body = json.dumps({"reason": "oversize", "scope": "request"}).encode()
    np_ = fresh_proxy(monkeypatch, lambda *a, **k: (503, body, "application/json"))
    with pytest.raises(RenderUnavailableError) as ex:
        np_.submit_gpu_job("sdapi/v1/txt2img", {"prompt": "a rock"})
    assert ex.value.reason == "oversize" and ex.value.scope == "request"
