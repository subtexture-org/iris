"""The caller-timeout ordering machinery is gone; /upscale's timeout has its real name."""
from fastapi.testclient import TestClient

from m_support import FakeUpstream, fresh_proxy, iris_config


def test_x_worker_timeout_is_ignored_on_render(monkeypatch, tmp_path):
    """A caller timeout below any Iris number used to be a 422. It is now just a header."""
    from iris import door
    fake = FakeUpstream()
    fresh_proxy(monkeypatch, fake)
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        for app in (door.app, __import__("iris.server", fromlist=["app"]).app):
            r = TestClient(app).post("/render", json={"prompt": "a rock"},
                                     headers={"X-Worker-Timeout": "1"})
            assert r.status_code == 200, r.text


def test_no_boot_check_on_timeout_ordering(tmp_path):
    """Any value of the old keys starts: nothing refuses to boot over them."""
    from iris import door, server
    assert not hasattr(server, "_assert_timeout_ordering")
    assert not hasattr(server, "_assert_caller_timeout")
    with iris_config(tmp_path, "render:\n  timeout_secs: 600\n  worker_client_timeout_secs: 5\n"):
        for app in (server.app, door.app):
            names = {getattr(h, "__name__", "") for h in app.router.on_startup}
            assert "_assert_timeout_ordering" not in names


def test_upscale_timeout_key_and_its_old_name(tmp_path):
    from iris import eye
    with iris_config(tmp_path, ""):
        assert eye._upscale_timeout_secs() == 90.0
    with iris_config(tmp_path, "render:\n  timeout_secs: 45\n"):
        assert eye._upscale_timeout_secs() == 45.0            # the old name still works
    with iris_config(tmp_path, "render:\n  timeout_secs: 45\n  upscale_timeout_secs: 30\n"):
        assert eye._upscale_timeout_secs() == 30.0            # the new name wins
