"""Small fixes: /upscale reads no path a request names unless the operator allowed the
folder, /move has a timeout, see() spawns with this interpreter, one compose model is
held at a time, and the dead stub is gone."""
import base64
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from m_support import fresh_proxy, iris_config, png_bytes


def test_the_hidden_states_stub_is_gone():
    from iris import Eye, config
    assert not hasattr(Eye, "text_hidden_states")
    yml = (Path(config.__file__).parent / "iris.default.yml").read_text()
    assert "text_hidden_states" not in yml


def test_see_spawns_with_this_interpreter(monkeypatch, tmp_path):
    from iris import Eye, eye as eye_mod
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="A grey rock.\nOBJECTS: rock\n",
                                           stderr="")

    monkeypatch.setattr(eye_mod.subprocess, "run", fake_run)
    img = tmp_path / "x.png"
    img.write_bytes(png_bytes())
    with iris_config(tmp_path, ""):
        out = Eye(model="test/model", dummy_image=tmp_path / "d.png").see(img)
    assert seen["cmd"][:3] == [sys.executable, "-m", "mlx_vlm.generate"]
    assert out["caption"] == "A grey rock." and out["sceneObjects"] == ["rock"]


# ── /upscale ──────────────────────────────────────────────────────────────────

class _Upscaler:
    def __init__(self):
        self.posts = []

    def __call__(self, upstream_path, *, method="GET", body=None, headers=None, timeout=None):
        self.posts.append({"path": upstream_path.strip("/"), "json": json.loads(body),
                           "timeout": timeout})
        out = base64.b64encode(png_bytes((8, 8))).decode()
        return 200, json.dumps({"image": out}).encode(), "application/json"


def _upscale_rig(monkeypatch, tmp_path, extra_yml=""):
    from iris import door
    fake = _Upscaler()
    fresh_proxy(monkeypatch, fake)
    return TestClient(door.app), fake, iris_config(
        tmp_path, f"dummy_image: {tmp_path / 'dummy.png'}\n" + extra_yml)


def test_upscale_takes_the_image_itself(monkeypatch, tmp_path):
    client, fake, cfg = _upscale_rig(monkeypatch, tmp_path)
    src = base64.b64encode(png_bytes()).decode()
    with cfg:
        r = client.post("/upscale", json={"image_b64": src, "scale": 2})
    assert r.status_code == 200, r.text
    assert r.json()["width"] == 8 and r.json()["height"] == 8
    assert fake.posts[0]["path"] == "sdapi/v1/extra-single-image"
    assert fake.posts[0]["json"]["image"] == src
    assert fake.posts[0]["timeout"] == 90.0


def test_upscale_reads_no_file_path_by_default(monkeypatch, tmp_path):
    client, fake, cfg = _upscale_rig(monkeypatch, tmp_path)
    secret = tmp_path / "private.png"
    secret.write_bytes(png_bytes())
    with cfg:
        r = client.post("/upscale", json={"image_path": str(secret)})
        assert r.status_code == 403, r.text
        assert "paths.upscale_root" in r.json()["detail"]
        assert client.post("/upscale", json={}).status_code == 422
        assert client.post("/upscale", json={"image_b64": "not base64!"}).status_code == 422
        assert client.post("/upscale", json={"image_b64": "QUJD", "scale": "big"}).status_code == 422
    assert fake.posts == []


def test_upscale_reads_a_path_only_inside_the_configured_folder(monkeypatch, tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    (root / "in.png").write_bytes(png_bytes())
    outside = tmp_path / "outside.png"
    outside.write_bytes(png_bytes())
    (root / "link.png").symlink_to(outside)
    client, fake, cfg = _upscale_rig(monkeypatch, tmp_path,
                                     f"paths:\n  upscale_root: {root}\n")
    with cfg:
        assert client.post("/upscale", json={"image_path": str(root / "in.png")}).status_code == 200
        assert len(fake.posts) == 1
        for bad in (outside, root / ".." / "outside.png", root / "link.png",
                    str(root) + "-sibling/x.png"):
            r = client.post("/upscale", json={"image_path": str(bad)})
            assert r.status_code == 403, f"{bad}: {r.status_code}"
        assert client.post("/upscale", json={"image_path": str(root / "nope.png")}).status_code == 404
    assert len(fake.posts) == 1


# ── /move ─────────────────────────────────────────────────────────────────────

def test_move_has_a_timeout_and_runs_off_the_event_loop(monkeypatch, tmp_path):
    import inspect
    from iris import eye as eye_mod, server
    assert not inspect.iscoroutinefunction(server.move)
    spike = tmp_path / "hy"
    (spike / ".venv" / "bin").mkdir(parents=True)
    (spike / ".venv" / "bin" / "python").write_text("")
    (spike / "local_infer.py").write_text("")
    (spike / "motion_out").mkdir()
    seen = {}

    def never_returns(cmd, **kw):
        seen["timeout"] = kw.get("timeout")
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(eye_mod.subprocess, "run", never_returns)
    cfg = (f"paths:\n  hy_motion_spike: {spike}\n  hy_motion_timeout_secs: 7\n"
           f"dummy_image: {tmp_path / 'dummy.png'}\n")
    with iris_config(tmp_path, cfg):
        r = TestClient(server.app, raise_server_exceptions=False).post(
            "/move", data={"text": "a person waves", "out_dir": str(tmp_path / "out")})
    assert seen["timeout"] == 7.0
    assert r.status_code == 504, r.text
    assert "hy_motion_timeout_secs" in r.json()["detail"]


# ── the compose model cache ───────────────────────────────────────────────────

@pytest.fixture
def fake_mlx_lm(monkeypatch):
    loads = []
    mod = types.ModuleType("mlx_lm")

    class Tok:
        chat_template = None

        def encode(self, s):
            return s.split()

    def load(model_id):
        loads.append(model_id)
        return (f"weights:{model_id}", Tok())

    mod.load = load
    mod.generate = lambda model, tok, **kw: f"a scene by {model}"
    sample = types.ModuleType("mlx_lm.sample_utils")
    sample.make_sampler = lambda **kw: None
    sample.make_logits_processors = lambda **kw: None
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", sample)
    return loads


def test_one_compose_model_is_held_at_a_time(fake_mlx_lm, tmp_path):
    from iris import Eye
    assert not hasattr(Eye, "_compose_cache")
    with iris_config(tmp_path, ""):
        e = Eye(model="test/vl", dummy_image=tmp_path / "d.png", text_model="test/text")
        brief = {"must_have": "a rock"}
        a = e.compose2(brief, compose_model="acme/a")
        e.compose2(brief, compose_model="acme/a")
        assert fake_mlx_lm == ["acme/a"]                       # loaded once, reused
        assert a["compose_model"] == "acme/a" and a["prompt"] == "a scene by weights:acme/a"
        e.compose2(brief, compose_model="acme/b")
        assert e._compose_model[0] == "acme/b"                 # a was dropped, not kept
        out = e.compose(brief, compose_model="acme/b")         # /compose shares the slot
        assert fake_mlx_lm == ["acme/a", "acme/b"]
        assert out["compose_model"] == "acme/b"
        # another Eye does not see this one's model
        assert Eye(model="x", dummy_image=tmp_path / "d.png")._compose_model is None


def test_health_names_the_sam3_model_that_is_loaded(monkeypatch):
    """With no checkpoint configured, health names the default weights, the same
    name the loader passes on."""
    from iris import eye as eye_mod
    from iris import server

    class Stub:
        model, embed_model, text_model, sam3_checkpoint = "vl", "embed", "text", None

        def __getattr__(self, name):                  # nothing is loaded
            return None
    e = Stub()
    monkeypatch.setattr(server, "eye", lambda: e)
    assert server.health()["models"]["sam3"] == eye_mod.SAM3_DEFAULT_REPO == "mlx-community/sam3-image"
    e.sam3_checkpoint = "example/sam3-8bit"
    assert server.health()["models"]["sam3"] == "example/sam3-8bit"


# ── a failed caption or pose is never an empty 200 ───────────────────────────────

def _see_exits(monkeypatch, tmp_path, image_bytes):
    from iris import Eye, eye as eye_mod
    monkeypatch.setattr(eye_mod.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, stdout="", stderr="boom"))
    img = tmp_path / "x.png"
    img.write_bytes(image_bytes)
    with iris_config(tmp_path, ""):
        return Eye(model="test/model", dummy_image=tmp_path / "d.png").see(img)


def test_a_caption_process_that_fails_on_a_good_image_is_transient(monkeypatch, tmp_path):
    from iris.eye import SeePassError
    with pytest.raises(SeePassError, match="exited 1"):
        _see_exits(monkeypatch, tmp_path, png_bytes())


def test_a_file_that_is_not_an_image_is_unseeable_not_transient(monkeypatch, tmp_path):
    assert _see_exits(monkeypatch, tmp_path, b"not an image") == {}


class _FakeEye:
    def __init__(self, see=None, pose=None):
        self._see, self._pose = see, pose

    def see(self, p, max_tokens=0):
        return self._see

    def see_pose(self, p, with_keypoints=True):
        if isinstance(self._pose, Exception):
            raise self._pose
        return self._pose


def _irisd(monkeypatch, fake):
    from iris import server
    monkeypatch.setattr(server, "eye", lambda: fake)
    monkeypatch.setattr(server, "_provenance", lambda kind: {"model": "m"})
    return TestClient(server.app)


def test_see_with_nothing_seen_answers_422_and_a_caption_answers_200(monkeypatch):
    files = {"image": ("x.png", png_bytes(), "image/png")}
    r = _irisd(monkeypatch, _FakeEye(see={})).post("/see", files=files)
    assert r.status_code == 422 and r.json()["error"] == "unseeable_image" and r.json()["detail"]
    r = _irisd(monkeypatch, _FakeEye(see={"caption": "A grey rock."})).post("/see", files=files)
    assert r.status_code == 200 and r.json()["caption"] == "A grey rock."


def test_see_pose_tells_nobody_from_unreadable_from_a_failed_model(monkeypatch):
    from iris.eye import PoseFailedError, UnseeableError
    files = {"image": ("x.png", png_bytes(), "image/png")}
    r = _irisd(monkeypatch, _FakeEye(pose={"keypoints": []})).post("/see_pose", files=files)
    assert r.status_code == 200 and r.json() == {"keypoints": [], "model": "m"}
    r = _irisd(monkeypatch, _FakeEye(pose=UnseeableError("no decode"))).post("/see_pose", files=files)
    assert r.status_code == 422 and r.json()["error"] == "unseeable_image"
    r = _irisd(monkeypatch, _FakeEye(pose=PoseFailedError("onnx"))).post("/see_pose", files=files)
    assert r.status_code == 503 and r.json()["unavailable"] == "pose_model"
    assert r.headers["retry-after"] == "5"


def test_the_pose_function_raises_for_a_missing_or_undecodable_image(tmp_path):
    from iris import Eye
    from iris.eye import UnseeableError
    eye = Eye.__new__(Eye)
    with pytest.raises(UnseeableError):
        eye.see_pose(tmp_path / "absent.png")


def test_pose_with_no_person_detected_returns_nobody(tmp_path):
    """No detected box is an empty result; the pose model is not run on the whole frame."""
    from iris import Eye
    pytest.importorskip("cv2")                 # the pose extra; not in the base install
    pytest.importorskip("rtmlib")

    class _Rtmw:
        def __init__(self, boxes):
            self.boxes, self.posed = boxes, 0

        def det_model(self, img):
            return self.boxes

        def pose_model(self, img, bboxes):
            import numpy as np
            self.posed += 1
            return np.ones((len(bboxes), 133, 2)), np.ones((len(bboxes), 133))

    img = tmp_path / "x.png"
    img.write_bytes(png_bytes((32, 32)))
    eye = Eye.__new__(Eye)
    eye._pose_rtmw = nobody = _Rtmw([])
    assert eye.see_pose(img)["keypoints"] == [] and nobody.posed == 0
    eye._pose_rtmw = _Rtmw([[0, 0, 8, 8], [8, 8, 16, 16]])
    out = eye.see_pose(img)["keypoints"]
    assert len(out) == 2 and len(out[0]) == 133
