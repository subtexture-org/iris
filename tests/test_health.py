"""One definition of ok: GET /health, GET /iris/health and `iris status` agree."""
import time

import pytest
from fastapi.testclient import TestClient

READY = {"sam3": True, "vl": True, "embed": True, "text": True}
LOADING = {"sam3": True, "vl": False, "embed": True, "text": True}
NONE = {"sam3": False, "vl": False, "embed": False, "text": False}


def _rig(monkeypatch, *, irisd="up", ready=READY, models_off=False, side=None):
    """A door whose irisd reading (live probe and poller cache alike) and sidecar cache
    are what the test says."""
    import httpx
    from iris import config, door, telemetry
    now = time.time()
    cache = {"irisd": {"enabled": True, "url": "http://127.0.0.1:7500", "at": now,
                       "up": irisd == "up", **({"ready": ready, "local_models_load_at_boot": not models_off}
                                               if irisd == "up" else {"error": "ConnectError"})}}
    for name, s in (side or {}).items():
        cache[name] = {"enabled": True, "url": "http://127.0.0.1:1", "at": now} | s
    monkeypatch.setattr(telemetry, "_sidecars", cache)

    class R:
        status_code = 200

        def json(self):
            return {"ok": True, "ready": ready, "local_models_load_at_boot": not models_off}

    def get(url, **kw):
        if irisd != "up":
            raise httpx.ConnectError("refused")
        return R()
    monkeypatch.setattr(httpx, "get", get)
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        (not models_off) if k == ("local_models_load_at_boot",) else real(*k, default=default)))
    door._last_mlx.clear()
    monkeypatch.setattr(door, "_alarm", door._Alarm())
    return door


CASES = [
    # name, rig arguments, ok, down
    ("all ready", {}, True, []),
    ("models loading", {"ready": LOADING}, False, ["models"]),
    ("models off is healthy", {"ready": NONE, "models_off": True}, True, []),
    ("irisd down", {"irisd": "down"}, False, ["irisd"]),
    ("sidecar up", {"side": {"gliner": {"up": True, "status": 200}}}, True, []),
    ("sidecar loading", {"side": {"gliner": {"up": False, "status": 200, "loading": True}}}, False, ["gliner"]),
    ("sidecar failed", {"side": {"gliner": {"up": False, "status": 200, "error": "OSError"}}}, False, ["gliner"]),
    ("sidecar not answering", {"side": {"embed8b": {"up": False, "error": "ConnectError"}}}, False, ["embed8b"]),
    ("disabled sidecar ignored", {"side": {"gliner": {"enabled": False}}}, True, []),
    ("two things", {"ready": LOADING, "side": {"face": {"up": False}}}, False, ["face", "models"]),
]


@pytest.mark.parametrize("name, rig, ok, down", CASES, ids=[c[0] for c in CASES])
def test_health_routes_and_status_agree(monkeypatch, name, rig, ok, down):
    door = _rig(monkeypatch, **rig)
    c = TestClient(door.app)
    live, mem = c.get("/health").json(), c.get("/iris/health").json()
    for body in (live, mem):
        assert body["ok"] is ok, body
        assert body.get("down", []) == down
    assert live["local_models_load_at_boot"] == mem["local_models_load_at_boot"] == (not rig.get("models_off", False))
    assert live["ready"] == mem["ready"]
    lines = door._status_lines(mem, 123)
    assert ("— ok" in lines[0]) is ok
    for thing in down:
        assert thing in lines[0]


def test_status_says_models_off_and_never_loading_when_models_are_switched_off(monkeypatch):
    door = _rig(monkeypatch, ready=NONE, models_off=True,
                side={"gliner": {"up": True, "status": 200},
                      "embed8b": {"up": False, "status": 200, "loading": True},
                      "dino": {"enabled": False}})
    from iris import paths
    body = TestClient(door.app).get("/iris/health").json()
    text = "\n".join(door._status_lines(body, 4242))
    assert "LOADING" not in text and "models loading" not in text
    assert "models off" in text
    assert f"door UP on :7406 (pid 4242)" in text and "auth permissive" in text
    assert str(paths.log_file("iris")) in text and str(paths.log_file("irisd")) in text
    assert str(paths.log_file("iris-gliner")) in text
    assert "embed8b" in text and "loading" in text
    assert "arke" in text and "not managed by iris" in text
    assert "dino" not in text                                   # disabled: not listed


def test_status_exits_1_when_not_ok_and_when_the_door_is_down(monkeypatch, capsys):
    from iris import door, proc
    monkeypatch.setattr(proc, "find_daemon", lambda *a: None)
    monkeypatch.setattr(door, "_iris_health", lambda timeout=2.0: None)
    with pytest.raises(SystemExit) as e:
        door._status()
    assert e.value.code == 1 and "DOWN" in capsys.readouterr().out
    monkeypatch.setattr(door, "_iris_health", lambda timeout=2.0: {
        "ok": False, "down": ["irisd"], "port": 7406, "sidecars": {}, "authMode": "permissive"})
    with pytest.raises(SystemExit) as e:
        door._status()
    assert e.value.code == 1 and "NOT OK — down: irisd" in capsys.readouterr().out
    monkeypatch.setattr(door, "_iris_health", lambda timeout=2.0: {
        "ok": True, "port": 7406, "authMode": "permissive", "ready": READY,
        "sidecars": {"irisd": {"enabled": True, "up": True}}})
    with pytest.raises(SystemExit) as e:
        door._status()
    assert e.value.code == 0


def test_iris_health_keeps_its_fields_and_adds_the_stack_ones(monkeypatch):
    door = _rig(monkeypatch, side={"gliner": {"up": True, "status": 200},
                                   "face": {"up": False, "error": "ConnectError"},
                                   "dino": {"enabled": False}})
    import iris
    from iris import telemetry
    monkeypatch.setattr(telemetry, "last2h", telemetry.Last2h())
    for ms in (10, 20, 30, 1000):
        telemetry.last2h.record("render", True, ms)
    body = TestClient(door.app).get("/iris/health").json()
    # the fields callers already read
    for key in ("ok", "service", "role", "port", "config_source", "sidecars", "percept", "last2h"):
        assert key in body
    assert body["service"] == "iris" and body["role"] == "door" and body["port"] == 7406
    l2 = body["last2h"]
    for key in ("processed", "failed", "meanMs", "byKind", "bucketSeconds", "bucketStartEpoch",
                "processedBuckets", "failedBuckets"):
        assert key in l2
    assert l2["processed"] == 4 and l2["meanMs"] == 265.0 and len(l2["processedBuckets"]) == 24
    r = l2["byKind"]["render"]
    assert list(l2["byKind"]) == ["render"] and (r["processed"], r["failed"], r["meanMs"]) == (4, 0, 265.0)
    assert sum(r["processedBuckets"]) == 4
    # the additions
    assert l2["maxMs"] == 1000.0 and l2["p95Ms"] == 1000.0
    assert body["version"] == iris.__version__
    assert body["authMode"] == "permissive"
    assert body["startedAt"].endswith("Z") and "T" in body["startedAt"]
    assert body["configuredCapabilities"] == [                 # the shipped default
        "see", "see_embed", "vl", "embed", "segment", "generate_text", "compose",
        "percept/segment", "percept/embed", "percept/pose", "render", "upscale"]
    ula = body["upstreamLastAnswer"]
    assert set(ula) == {"irisd", "gliner", "face"}             # enabled ones only
    assert ula["gliner"]["ok"] is True and ula["gliner"]["status"] == "up"
    assert ula["face"] == {"ok": False, "status": "down", "detail": "ConnectError",
                           "asOf": ula["face"]["asOf"], "at": ula["face"]["asOf"]}
    assert ula["face"]["asOf"].endswith("Z")


def test_an_empty_window_reports_zero_for_the_new_fields():
    from iris import telemetry
    snap = telemetry.Last2h().snapshot()
    assert snap["processed"] == 0 and snap["meanMs"] is None
    assert snap["p95Ms"] == 0.0 and snap["maxMs"] == 0.0


def test_iris_health_reads_memory_only(monkeypatch):
    """No probe from the handler: with every HTTP call forbidden it still answers."""
    door = _rig(monkeypatch)
    import httpx
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("/iris/health made a request"))
    assert TestClient(door.app).get("/iris/health").json()["ok"] is True


def test_capabilities_follow_config(monkeypatch):
    from iris import config, door
    real = config.get
    over = {("local_models_load_at_boot",): False, ("render", "url"): "",
            ("phala",): {"enabled": True}, ("gliner",): {"enabled": True, "url": "http://127.0.0.1:7505"}}
    monkeypatch.setattr(config, "get", lambda *k, default=None: over.get(k, real(*k, default=default)))
    assert door._configured_capabilities() == ["percept/vlm", "gliner2-decide", "gliner2-extract"]
    over[("phala",)] = {"enabled": False}
    over[("gliner",)] = {"enabled": False}
    assert door._configured_capabilities() == []               # nothing configured: an empty list
    # a percept node that is found brings its four routes with it, local models or not
    from iris import percept
    monkeypatch.setattr(percept, "_nodes", {"percept-1": {"url": "http://10.64.0.1:8000", "online": True,
                                                         "ready": True, "error": None}})
    assert door._configured_capabilities() == [
        "percept/segment", "percept/embed", "percept/pose", "percept/depth"]


@pytest.mark.parametrize("status, body, expect", [
    (200, {"ok": True, "loaded": True}, {"up": True}),
    (200, {"ok": False, "loaded": False, "error": None}, {"up": False, "loading": True}),
    (200, {"ok": False, "error": "OSError: no weights"}, {"up": False, "error": "OSError: no weights"}),
    (200, {"status": "ok"}, {"up": True}),                      # llama-server has no "ok" key
    (503, {"error": {"message": "Loading model"}}, {"up": False}),
    (200, None, {"up": True}),                                  # not JSON: the status decides
])
def test_a_sidecar_is_up_only_when_its_model_reports_loaded(monkeypatch, status, body, expect):
    import httpx
    from iris import telemetry

    class R:
        status_code = status

        def json(self):
            if body is None:
                raise ValueError("not json")
            return body
    monkeypatch.setattr(httpx, "get", lambda url, **kw: R())
    _, out = telemetry._probe("gliner", {"enabled": True, "url": "http://127.0.0.1:1", "path": "/health"})
    for k, v in expect.items():
        assert out[k] == v
    if expect["up"]:
        assert "loading" not in out and "error" not in out
    assert telemetry._probe("gliner", {"enabled": False, "url": "x", "path": "/health"})[1] == \
        {"enabled": False, "url": "x"}                          # disabled: never probed


@pytest.mark.parametrize("env, file_text, expect", [
    (None, None, "permissive"),                                 # no file
    (None, "ports = 1\n", "permissive"),                        # no key
    (None, 'auth_mode = "enforced"\n', "enforced"),
    (None, "auth_mode = 'permissive'  # local\n", "permissive"),
    (None, 'auth_mode = "enforcd"\n', "enforced"),              # unknown value: fail closed
    (None, "auth_mode = permissive\n", "enforced"),             # not a quoted string
    (None, '[section]\nauth_mode = "enforced"\n', "permissive"),   # not top-level
    ("enforced", 'auth_mode = "permissive"\n', "enforced"),     # the variable wins
    ("permissive", 'auth_mode = "enforced"\n', "permissive"),
    ("nonsense", None, "enforced"),
    ("  ", 'auth_mode = "enforced"\n', "enforced"),             # blank variable = unset
])
def test_auth_mode_resolution(monkeypatch, env, file_text, expect):
    from iris import paths, subtexture_auth
    if env is not None:
        monkeypatch.setenv("SUBTEXTURE_AUTH_MODE", env)
    f = paths.global_config_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        if file_text is not None:
            f.write_text(file_text)
        assert subtexture_auth.Gate().mode() == expect
    finally:
        f.unlink(missing_ok=True)


def test_a_capability_that_is_off_says_so_in_a_form_a_program_can_act_on(monkeypatch):
    """Every disabled route answers 503 with error capability_unconfigured, the
    capability's name and the config key to set, and keeps the older fields."""
    from iris import door
    c = TestClient(door.app)
    img = {"image": ("a.png", b"PNG", "image/png")}
    cases = [("/percept/vlm-jev", {"json": {}}, "vlm.jev", "vlm.jev.enabled"),
             ("/percept/video-embed", {"files": {"video": ("a.mp4", b"x")}}, "embed8b", "embed8b.enabled"),
             ("/percept/ocr", {"files": img}, "apple_vision", "apple_vision.enabled"),
             ("/gliner2-extract", {"json": {}}, "gliner", "gliner.enabled"),
             ("/gliner2-decide", {"json": {}}, "gliner", "gliner.enabled"),
             ("/percept/embed-8b", {"files": img}, "embed8b", "embed8b.enabled"),
             ("/percept/siglip2", {"files": img}, "siglip2", "siglip2.enabled"),
             ("/percept/iqa", {"files": img}, "iqa", "iqa.enabled"),
             ("/percept/rerank", {"files": {"document": ("a.png", b"PNG", "image/png")}}, "rerank", "rerank.enabled"),
             ("/percept/face", {"files": img}, "face", "face.enabled"),
             ("/percept/dino", {"files": img}, "dino", "dino.enabled"),
             ("/percept/vlm", {"json": {}}, "vlm", "phala.enabled")]
    for route, kw, capability, key in cases:
        r = c.post(route, **kw)
        body = r.json()
        assert r.status_code == 503 and r.headers["retry-after"], route
        assert body["error"] == "capability_unconfigured" and body["capability"] == capability, route
        assert key in body["hint"] and "iris/config.toml" in body["hint"], route
        assert body["reason"] == "backend_down" and body["scope"] == "fleet" and body["detail"], route
    assert c.post("/percept/vlm", json={}).json()["unavailable"] == "vlm"
    from iris import percept
    monkeypatch.setattr(percept, "spec", lambda: None)
    body = c.post("/percept/embed", data={"text": "x"}).json()
    assert body["error"] == "capability_unconfigured" and body["capability"] == "embed"
    assert "percept.enabled" in body["hint"]


def test_the_example_config_is_the_minimal_remote_only_setup(monkeypatch):
    """config.example.toml loads, turns local models and percept off, leaves captions
    to the one remote API, and health is ok with irisd up and models off."""
    from pathlib import Path
    from iris import config, paths
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    monkeypatch.setenv("IRIS_CONFIG", str(example))
    config.reload()
    assert str(example) in config.source()
    assert config.get("local_models_load_at_boot") is False
    assert config.get("phala", "enabled") is True
    assert config.get("server", "port") == 7406               # everything else: the packaged default
    key = paths.secret_file("phala-api-key")
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("k\n")
    key.chmod(0o600)
    try:
        from iris import phala
        assert phala._api_key(phala.spec()) == "k"
        from iris import door
        assert door._configured_capabilities() == ["percept/vlm"]
        assert door._load_at_boot() is False
        assert door._down(True, NONE, {}) == []                # irisd up, models off: ok
    finally:
        key.unlink()


def test_a_busy_irisd_keeps_the_models_it_last_reported(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from iris import door, telemetry
    spec = {"irisd": {"enabled": True, "url": "http://127.0.0.1:1", "path": "/health"}}
    monkeypatch.setattr(telemetry, "sidecar_specs", lambda: spec)
    monkeypatch.setattr(telemetry, "_sidecars", {})
    readings = iter([
        {"enabled": True, "url": "u", "up": True, "status": 200, "ready": dict(READY), "tier": "medium"},
        {"enabled": True, "url": "u", "up": True, "busy": True},
        {"enabled": True, "url": "u", "up": False, "error": "ConnectError"},
        {"enabled": True, "url": "u", "up": True, "busy": True},
    ])
    monkeypatch.setattr(telemetry, "_probe", lambda name, s: (name, next(readings)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        telemetry.poll_once(pool)                     # answered
        telemetry.poll_once(pool)                     # busy: the roster stays
        side = telemetry.sidecars()
        assert side["irisd"]["ready"] == READY and side["irisd"]["tier"] == "medium"
        assert door._down(*door._irisd_cached(side), side) == []
        telemetry.poll_once(pool)                     # down: nothing is carried
        assert "ready" not in telemetry.sidecars()["irisd"]
        telemetry.poll_once(pool)                     # busy after a restart: not known yet
        assert "ready" not in telemetry.sidecars()["irisd"]


def test_a_failed_request_is_counted_as_failed_and_not_as_processed():
    from iris import telemetry
    ring, t0 = telemetry.Last2h(), 1_000_000 * 300
    ring.record("render", True, 100.0, now=t0)
    ring.record("render", False, 300.0, now=t0)
    ring.record("percept/depth", False, 2.0, now=t0)
    snap = ring.snapshot(now=t0)
    assert (snap["processed"], snap["failed"], snap["meanMs"]) == (1, 2, 134.0)
    assert {k: {f: v[f] for f in ("processed", "failed", "meanMs")} for k, v in snap["byKind"].items()} == \
        {"percept/depth": {"processed": 0, "failed": 1, "meanMs": 2.0},
         "render": {"processed": 1, "failed": 1, "meanMs": 200.0}}
    assert (snap["processedBuckets"][-1], snap["failedBuckets"][-1]) == (1, 2)


def test_each_route_has_its_own_sparkline():
    from iris import telemetry
    ring, t0 = telemetry.Last2h(), 1_000_000 * 300
    ring.record("percept/depth", True, 5.0, now=t0 - 600)       # two buckets back
    ring.record("percept/depth", True, 5.0, now=t0)
    ring.record("percept/depth", False, 5.0, now=t0)
    ring.record("percept/pose", True, 5.0, now=t0)
    by = ring.snapshot(now=t0)["byKind"]
    assert len(by["percept/depth"]["processedBuckets"]) == telemetry.BUCKETS
    assert by["percept/depth"]["processedBuckets"][-3:] == [1, 0, 1]
    assert by["percept/depth"]["failedBuckets"][-3:] == [0, 0, 1]
    assert by["percept/pose"]["processedBuckets"][-3:] == [0, 0, 1]


def test_a_helper_that_names_its_model_has_it_in_its_entry(monkeypatch):
    import httpx
    from iris import telemetry

    class R:
        status_code = 200

        def json(self):
            return {"ok": True, "role": "dino", "model": "example-vit", "provider": "box",
                    "backend": "onnx-cpu", "ready": {"x": True}, "tier": 3}
    monkeypatch.setattr(httpx, "get", lambda url, **kw: R())
    _, out = telemetry._probe("dino", {"enabled": True, "url": "http://127.0.0.1:1", "path": "/healthz"})
    assert (out["model"], out["provider"], out["backend"]) == ("example-vit", "box", "onnx-cpu")
    assert "ready" not in out and "tier" not in out and "role" not in out


def test_every_capability_name_is_a_kind_a_route_is_counted_under():
    """A name in configuredCapabilities is what last2h.byKind calls the same work."""
    from iris import door, telemetry
    paths = {r.path for r in door.app.routes if hasattr(r, "path")}
    kinds = {telemetry.kind_of(p) for p in paths}
    named = set(door._IRISD_KINDS) | {k for ks in door._SIDECAR_KINDS.values() for k in ks} | {
        "percept/segment", "percept/embed", "percept/pose", "percept/depth", "percept/vlm",
        "percept/face", "percept/dino", "render", "upscale"}
    irisd_only = set(door._IRISD_KINDS)        # relayed by the catch-all route, not declared here
    assert named - irisd_only <= kinds, named - irisd_only - kinds
    assert telemetry.kind_of("/gen/anything/pick") == "gen/anything"
