"""The log carries sizes, settings and timings; never the text or image a caller sent."""
import base64

from fastapi.testclient import TestClient

from m_support import FakeUpstream, fresh_proxy, iris_config, png_bytes

SECRET = "a lighthouse keeper named Zebediah counting marbles"
NEGATIVE = "blurry quokka"


def test_loggable_keeps_settings_and_drops_text():
    from iris import neoforge_proxy as np_
    out = np_.loggable({"prompt": SECRET, "negative_prompt": NEGATIVE, "steps": 8,
                        "cfg_scale": 1.0, "sampler_name": "Euler", "tiling": False,
                        "init_images": ["QUJD"], "styles": ["x"],
                        "override_settings": {"a": 1}, "seed": None})
    assert out["steps"] == 8 and out["cfg_scale"] == 1.0 and out["tiling"] is False
    assert out["sampler_name"] == "Euler" and out["seed"] is None
    assert out["prompt"] == f"<str {len(SECRET)} chars>"
    assert SECRET not in str(out) and NEGATIVE not in str(out) and "QUJD" not in str(out)


def test_a_render_logs_no_prompt_text(monkeypatch, tmp_path, capsys):
    from iris import server
    fake = FakeUpstream()
    fresh_proxy(monkeypatch, fake)
    ref = base64.b64encode(png_bytes()).decode()
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        client = TestClient(server.app)
        r = client.post("/render", json={"prompt": SECRET, "negative_prompt": NEGATIVE,
                                         "steps": 8, "reference_b64": ref})
    assert r.status_code == 200, r.text
    assert fake.posts[0]["json"]["prompt"] == SECRET          # it did go upstream
    logged = "".join(capsys.readouterr())
    assert "neoforge-send" in logged and "iris.render: OK" in logged
    assert SECRET not in logged and "Zebediah" not in logged
    assert NEGATIVE not in logged
    assert ref not in logged
    assert "render: keys=" not in logged                      # the diagnostic dump is gone
