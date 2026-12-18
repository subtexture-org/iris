"""local_models_load_at_boot false means no model is loaded by any route that is not, by
purpose, a load-on-demand route; and the shipped defaults are the safe ones."""
import inspect
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from m_support import iris_config

OFF = "local_models_load_at_boot: false\ndummy_image: {dummy}\n"


@pytest.fixture
def off(tmp_path, monkeypatch):
    """irisd's app with models off. Any attempt to load or spawn a model fails the test."""
    from iris import eye as eye_mod, server

    def boom(*a, **k):
        raise AssertionError("a model load was attempted with models off")

    monkeypatch.setattr(eye_mod.subprocess, "run", boom)
    for name in ("mlx_vlm", "mlx_lm", "mlx_embeddings", "sam3"):
        monkeypatch.setitem(__import__("sys").modules, name, None)   # import → ImportError
    with iris_config(tmp_path, OFF.format(dummy=tmp_path / "dummy.png")):
        yield TestClient(server.app, raise_server_exceptions=False)


def _assert_unconfigured(r, capability, hint="local_models_load_at_boot"):
    assert r.status_code == 503, r.text
    body = r.json()
    assert body["error"] == "capability_unconfigured"
    assert body["capability"] == capability
    assert body["hint"] == hint


def _png(tmp_path) -> Path:
    from PIL import Image
    p = tmp_path / "x.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(p)
    return p


def test_shipped_defaults_are_safe():
    import yaml
    from iris import config
    default = yaml.safe_load(
        (Path(config.__file__).parent / "iris.default.yml").read_text())
    assert default["reload_every"] == 0
    assert default["local_models_load_at_boot"] is True
    from iris import Eye
    assert inspect.signature(Eye.__init__).parameters["reload_every"].default == 0


def test_see_does_not_spawn_a_model_when_models_are_off(off, tmp_path):
    png = _png(tmp_path)
    with png.open("rb") as f:
        r = off.post("/see", files={"image": ("x.png", f, "image/png")})
    _assert_unconfigured(r, "vlm")
    with png.open("rb") as f:
        r = off.post("/see", files={"image": ("x.png", f, "image/png")},
                     data={"resident": "true"})
    _assert_unconfigured(r, "vlm")


def test_see_embed_and_vl_refuse_when_models_are_off(off, tmp_path):
    png = _png(tmp_path)
    with png.open("rb") as f:
        _assert_unconfigured(off.post("/see_embed", files={"image": ("x.png", f)}), "vlm")
    with png.open("rb") as f:
        _assert_unconfigured(
            off.post("/vl", files={"image": ("x.png", f)}, data={"prompt": "what"}), "vlm")


def test_embed_segment_and_text_refuse_when_models_are_off(off, tmp_path):
    _assert_unconfigured(off.post("/embed", data={"text": "a rock"}), "embed")
    png = _png(tmp_path)
    with png.open("rb") as f:
        r = off.post("/segment", files={"image": ("x.png", f)}, data={"prompts": "rock"})
    _assert_unconfigured(r, "segment")
    _assert_unconfigured(off.post("/generate_text", data={"prompt": "hi"}), "text")
    _assert_unconfigured(off.post("/compose", json={"must_have": "a rock"}), "text")
    _assert_unconfigured(
        off.post("/compose?compose_model=some/other-model", json={"must_have": "a rock"}),
        "text")


def test_warmup_refuses_when_models_are_off_and_runs_on_the_loop_thread(off):
    from iris import server
    # async def: FastAPI runs it on the event-loop thread, where the boot load ran.
    assert inspect.iscoroutinefunction(server.warmup)
    _assert_unconfigured(off.post("/warmup"), "models")


def test_move_without_a_configured_engine_is_unconfigured_not_a_crash(tmp_path):
    from iris import server
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        client = TestClient(server.app, raise_server_exceptions=False)
        r = client.post("/move", data={"text": "a person waves"})
    _assert_unconfigured(r, "move", hint="paths.hy_motion_spike")


def test_health_still_answers_with_models_off(off):
    r = off.get("/health")
    assert r.status_code == 200 and r.json()["local_models_load_at_boot"] is False


def test_the_earlier_key_name_in_an_override_still_turns_the_models_off(tmp_path, monkeypatch):
    from iris import config
    p = tmp_path / "iris.yml"
    p.write_text("models:\n  load_at_boot: false\n")
    monkeypatch.setenv("IRIS_CONFIG", str(p))
    config.reload()
    try:
        assert config.get("local_models_load_at_boot") is False
        p.write_text("models:\n  load_at_boot: false\nlocal_models_load_at_boot: true\n")
        config.reload()
        assert config.get("local_models_load_at_boot") is True
    finally:
        monkeypatch.delenv("IRIS_CONFIG")
        config.reload()
