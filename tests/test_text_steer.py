"""text_steer: the rotation rule, the vector encoding, the request checks, and the
door's two relays. No model is loaded; the app runs with a stand-in."""
import base64
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient


def _b64(v):
    return base64.b64encode(np.asarray(v, dtype="<f2").tobytes()).decode("ascii")


def test_steer_keeps_each_length_and_turns_toward_v():
    mx = pytest.importorskip("mlx.core")
    from iris import text_steer
    h = mx.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    v = mx.array([0.0, 0.0, 1.0])
    out = np.array(text_steer.steer(h, v, 0.5))
    assert np.allclose(np.linalg.norm(out, axis=1), [5.0, 0.0, 1.0], atol=1e-5)   # lengths kept
    assert np.allclose(out[1], 0.0)                                              # zero row left alone
    assert out[0, 2] > 0 and out[2, 2] > 0                                       # turned toward v
    # a = 0 changes nothing
    assert np.allclose(np.array(text_steer.steer(h, v, 0.0)), np.array(h), atol=1e-6)


def test_steer_matches_punctum_rule():
    """h' = |h| norm(h_hat + a (v - (h_hat.v) h_hat)), written out in numpy."""
    mx = pytest.importorskip("mlx.core")
    from iris import text_steer
    rng = np.random.default_rng(0)
    h = rng.normal(size=(4, 16)).astype(np.float32)
    v = rng.normal(size=16).astype(np.float32)
    v_hat = v / np.linalg.norm(v)
    n = np.linalg.norm(h, axis=1, keepdims=True)
    hh = h / n
    t = v_hat - (hh @ v_hat)[:, None] * hh
    r = hh + 0.15 * t
    want = n * r / np.linalg.norm(r, axis=1, keepdims=True)
    got = np.array(text_steer.steer(mx.array(h), mx.array(v_hat), 0.15))
    assert np.allclose(got, want, atol=1e-5)


def test_vector_map_parsing():
    from iris import text_steer, vecserver
    vm = text_steer._vectors(json.dumps({"24": _b64([1, 0]), "_meta": {"judge": "x"}}))
    assert list(vm) == [24] and np.allclose(vm[24], [1, 0])
    assert text_steer._vectors("") == {} and text_steer._vectors(None) == {}
    for bad in ("not json", "[1]", json.dumps({"x": _b64([1])}), json.dumps({"3": "AA"})):
        with pytest.raises(vecserver.BadInput):
            text_steer._vectors(bad)


def test_encoding_round_trip():
    from iris import text_steer
    v = np.array([0.5, -0.25, 1.0], dtype=np.float32)
    assert np.allclose(text_steer.decode_f16le_b64(text_steer.encode_f16le_b64(v)), v)


@pytest.fixture
def client(monkeypatch):
    from iris import text_steer
    state = {"layers": 36, "dim": 2}
    monkeypatch.setattr(text_steer, "load", lambda s: state)
    monkeypatch.setattr(text_steer, "encode",
                        lambda st, prompts, taps: {"tapLayers": {str(t): t for t in taps},
                                                   "vectorsByTap": {}, "n": len(prompts)})

    def gen(st, prompt, system, max_tokens, eta, vectors):
        return {"text": f"{prompt}|{system}|{max_tokens}", "eta": eta, "taps": sorted(vectors)}
    monkeypatch.setattr(text_steer, "generate_steered", gen)
    s = {"model": "test/model", "host": "127.0.0.1", "port": 1}
    c = TestClient(text_steer.make_app(s, {"model": "test/model"}))
    for _ in range(200):
        if c.get("/health").json()["loaded"]:
            break
    return c


def test_requests_are_checked(client):
    assert client.post("/text-encode", json={"prompts": ["a"], "taps": [24]}).status_code == 200
    assert client.post("/text-encode", json={"prompts": [], "taps": [24]}).status_code == 400
    assert client.post("/text-encode", json={"prompts": ["a"], "taps": [24], "pool": "max"}).status_code == 400
    assert client.post("/text-encode", content=b"nope").status_code == 400
    r = client.post("/text-generate-steered",
                    json={"prompt": "p", "eta": 0.15, "vectorMapJson": json.dumps({"24": _b64([1, 0])})})
    assert r.status_code == 200 and r.json()["taps"] == [24] and r.json()["text"] == "p|None|180"
    assert client.post("/text-generate-steered", json={"prompt": ""}).status_code == 400
    assert client.post("/text-generate-steered", json={"prompt": "p", "maxTokens": 0}).status_code == 400
    assert client.post("/text-generate-steered",
                       json={"prompt": "p", "vectorMapJson": "garbage"}).status_code == 400


def test_door_refuses_when_disabled(monkeypatch):
    from iris import door, text_steer
    monkeypatch.setattr(text_steer, "settings",
                        lambda: {"enabled": False, "host": "127.0.0.1", "port": 1, "model": "m"})
    c = TestClient(door.app)
    r = c.post("/percept/text-encode", json={"prompts": ["a"], "taps": [1]})
    assert r.status_code == 503
