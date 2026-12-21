"""/render: sdapi fields go to the render server under their own names, unknown keys
are forwarded and not dropped, and what Horae sends and reads is unchanged."""
import base64

import pytest
from fastapi.testclient import TestClient

from m_support import FakeUpstream, fresh_proxy, iris_config, png_bytes


@pytest.fixture
def rig(monkeypatch, tmp_path):
    """(client, fake): the door's app (where callers reach /render) over a fake upstream."""
    from iris import door
    fake = FakeUpstream()
    fresh_proxy(monkeypatch, fake)
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        yield TestClient(door.app), fake


def test_what_horae_sends_and_reads(rig):
    client, fake = rig
    sent = {"prompt": "a rock on a shore", "width": 1024, "height": 1536, "steps": 8,
            "cfg_scale": 1, "seed": 42, "sampler_name": "Euler", "scheduler": "Simple",
            "batch_size": 1}
    r = client.post("/render", json=sent)
    assert r.status_code == 200, r.text
    post = fake.posts[0]
    assert post["path"] == "sdapi/v1/txt2img"
    assert post["json"] == {"prompt": "a rock on a shore", "width": 1024, "height": 1536,
                            "steps": 8, "cfg_scale": 1.0, "seed": 42,
                            "sampler_name": "Euler", "scheduler": "Simple", "batch_size": 1}
    body = r.json()
    assert body["images"] == [base64.b64encode(png_bytes()).decode()]
    assert body["png_b64"] == body["images"][0]
    assert set(body) == {"images", "png_b64", "count", "info", "width", "height",
                         "provenance"}
    assert body["count"] == 1 and body["info"]["seed"] == 7


def test_image_to_image_as_horae_sends_it(rig):
    client, fake = rig
    ref = base64.b64encode(png_bytes((8, 6))).decode()
    r = client.post("/render", json={"prompt": "a rock", "steps": 9, "reference_b64": ref,
                                     "denoising_strength": 0.4})
    assert r.status_code == 200, r.text
    post = fake.posts[0]
    assert post["path"] == "sdapi/v1/img2img"
    assert post["json"] == {"prompt": "a rock", "steps": 9, "init_images": [ref],
                            "denoising_strength": 0.4, "width": 8, "height": 6}


def test_unknown_sdapi_fields_are_forwarded_verbatim(rig):
    client, fake = rig
    r = client.post("/render", json={
        "prompt": "a rock", "subseed": 1234, "subseed_strength": 0.25,
        "enable_hr": True, "hr_scale": 1.5, "styles": ["one", "two"],
        "override_settings": {"CLIP_stop_at_last_layers": 2},
        "restore_faces": None})
    assert r.status_code == 200, r.text
    assert fake.posts[0]["json"] == {
        "prompt": "a rock", "subseed": 1234, "subseed_strength": 0.25,
        "enable_hr": True, "hr_scale": 1.5, "styles": ["one", "two"],
        "override_settings": {"CLIP_stop_at_last_layers": 2}}     # the null is left out


def test_native_init_images_makes_an_img2img(rig):
    client, fake = rig
    ref = base64.b64encode(png_bytes()).decode()
    r = client.post("/render", json={"prompt": "a rock", "init_images": [ref],
                                     "width": 64, "height": 64})
    assert r.status_code == 200, r.text
    post = fake.posts[0]
    assert post["path"] == "sdapi/v1/img2img"
    assert post["json"] == {"prompt": "a rock", "init_images": [ref],
                            "width": 64, "height": 64}


def test_older_field_names_still_map_and_the_sdapi_name_wins(rig):
    client, fake = rig
    r = client.post("/render", json={
        "prompt": "a rock", "dims": [640, 960], "guidance": 3.5, "sampler": "Euler",
        "negative": "blur", "render_url": "http://elsewhere:1"})
    assert r.status_code == 200, r.text
    assert fake.posts[0]["json"] == {
        "prompt": "a rock", "width": 640, "height": 960, "distilled_cfg_scale": 3.5,
        "sampler_name": "Euler", "negative_prompt": "blur"}
    r = client.post("/render", json={"prompt": "a rock", "sampler": "Euler",
                                     "sampler_name": "DPM++ 2M", "dims": [1, 1],
                                     "width": 512, "height": 768})
    assert fake.posts[1]["json"] == {"prompt": "a rock", "width": 512, "height": 768,
                                     "sampler_name": "DPM++ 2M"}


def test_loras_ride_in_the_prompt(rig):
    client, fake = rig
    r = client.post("/render", json={"prompt": "a rock",
                                     "loras": [{"name": "grain", "strength": 0.8},
                                               "soft:0.5", "plain"]})
    assert r.status_code == 200, r.text
    assert fake.posts[0]["json"] == {
        "prompt": "a rock <lora:grain:0.8> <lora:soft:0.5> <lora:plain:1.0>"}
    assert "loras" not in fake.posts[0]["json"]


def test_the_server_recipe_fills_only_what_the_caller_left_out(monkeypatch, tmp_path):
    from iris import door
    fake = FakeUpstream(options={"forge_preset": "fam", "fam_t2i_step": 8,
                                 "fam_t2i_cfg": 1, "fam_t2i_sampler": "Euler"})
    fresh_proxy(monkeypatch, fake)
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        r = TestClient(door.app).post("/render", json={"prompt": "a rock", "steps": 20,
                                                        "subseed": 5})
    assert r.status_code == 200, r.text
    assert fake.posts[0]["json"] == {"prompt": "a rock", "steps": 20, "subseed": 5,
                                     "cfg_scale": 1.0, "sampler_name": "Euler"}


@pytest.mark.parametrize("body", [
    {},
    {"prompt": "   "},
    {"prompt": "a rock", "width": "wide"},
    {"prompt": "a rock", "steps": [8]},
    {"prompt": "a rock", "dims": [1024]},
    {"prompt": "a rock", "loras": ["grain:strong"]},
    {"prompt": "a rock", "loras": "grain"},
])
def test_a_wrong_request_is_422_and_never_reaches_the_render_server(rig, body):
    client, fake = rig
    r = client.post("/render", json=body)
    assert r.status_code == 422, r.text
    assert fake.posts == []


def test_upstream_down_is_still_the_503_bounce(monkeypatch, tmp_path):
    from iris import door
    from iris.eye import RenderUnavailableError

    def down(*a, **k):
        raise RenderUnavailableError("render backend unreachable")

    fresh_proxy(monkeypatch, down)
    with iris_config(tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n"):
        r = TestClient(door.app).post("/render", json={"prompt": "a rock"})
    assert r.status_code == 503 and r.headers["retry-after"] == "10"
    assert r.json()["reason"] == "backend_down" and r.json()["scope"] == "fleet"


def test_with_no_render_url_the_render_routes_say_unconfigured(monkeypatch):
    """An empty render.url is refused by name, not sent to a default address."""
    from fastapi.testclient import TestClient

    from iris import config, door
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None:
                        "" if k == ("render", "url") else real(*k, default=default))
    c = TestClient(door.app)
    for method, path in (("POST", "/render"), ("POST", "/upscale"),
                         ("GET", "/neoforge/sdapi/v1/sd-models")):
        r = c.request(method, path)
        assert r.status_code == 503, path
        assert r.json()["error"] == "capability_unconfigured" and "render.url" in r.json()["hint"]
    assert "render" not in door._configured_capabilities()
