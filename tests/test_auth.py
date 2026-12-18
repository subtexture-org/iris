"""The door's gate: what each class of route answers in each auth mode, whoami, the
image_path refusal, and which token goes on to irisd and Arke."""
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from iris import subtexture_auth as st
from authkit import (ADMIN, DAY, ME, OTHER, header, key, legacy_claims, make_grant,
                     make_service_token, sign, x_of)

SOUL = st.SOUL_IRI


@pytest.fixture
def identity():
    """An identity directory with three keys (ME seed 1, OTHER seed 2, ADMIN seed 3),
    ADMIN as the machine owner, and helpers that make tokens."""
    cfg = st.SubtexturePaths.from_env().subtexture_config_dir()
    ident = cfg / "identity"
    ident.mkdir(parents=True, exist_ok=True)
    (ident / "jwks.json").write_text(json.dumps({"keys": [
        {"kty": "OKP", "crv": "Ed25519", "kid": ME, "x": x_of(1)},
        {"kty": "OKP", "crv": "Ed25519", "kid": OTHER, "x": x_of(2)},
        {"kty": "OKP", "crv": "Ed25519", "kid": ADMIN, "x": x_of(3)}]}))
    (ident / "owner.json").write_text(json.dumps(
        {"owner": f"{SOUL}{ADMIN}", "genesis": ADMIN, "since": 1}))
    now = int(time.time())
    grants = []

    def plain(kid=ME, seed=1, iat=None, exp=None):
        return "Bearer " + sign(key(seed), header(kid),
                                legacy_claims(kid, iat or now - 5, exp or now + 600))

    def service(scope, kid=ME, seed=1, name="render-ui"):
        jti = f"g{len(grants) + 1}"
        who = f"{SOUL}{kid}"
        g = make_grant(key(seed), kid, who, 9, scope, now - DAY, now + 89 * DAY, service=name, jti=jti)
        grants.append({"jti": jti, "grantor": kid, "service": name, "scope": scope, "x": x_of(9)})
        (ident / "grants.json").write_text(json.dumps({"grants": grants}))
        return "Bearer " + make_service_token(key(9), who, name, g, now - 5, now + 600)

    class Kit:
        pass

    kit = Kit()
    kit.dir, kit.config_dir, kit.plain, kit.service, kit.now = ident, cfg, plain, service, now
    yield kit
    for f in ident.iterdir():
        f.unlink()
    (cfg / "config.toml").unlink(missing_ok=True)


@pytest.fixture
def wire(monkeypatch):
    """The door with every onward hop answered in memory. `wire.seen` lists the
    requests the door sent on: (method, url, headers)."""
    from iris import door

    class Wire:
        seen: list = []

    w = Wire()
    w.seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        w.seen.append((request.method, str(request.url), dict(request.headers)))
        return httpx.Response(200, json={"ok": True})
    monkeypatch.setattr(door, "_aclient", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    w.client = TestClient(door.app)
    return w


def _enforce(monkeypatch):
    monkeypatch.setenv("SUBTEXTURE_AUTH_MODE", "enforced")


# Routes of every kind the door has: its own handlers, a disabled sidecar's, the
# relay to irisd, the API pages. None needs a backend to answer something.
USE_ROUTES = [("POST", "/see"), ("POST", "/warmup"), ("GET", "/meminfo"),
              ("POST", "/percept/segment"), ("POST", "/percept/vlm"), ("POST", "/percept/face"),
              ("POST", "/gliner2-extract"), ("GET", "/percept/health"),
              ("GET", "/gen"), ("POST", "/gen/video"), ("GET", "/docs"),
              ("POST", "/iris/health"), ("POST", "/render")]
OPEN_ROUTES = ["/iris/health", "/iris/whoami", "/openapi.json"]


# ── permissive, the default ──────────────────────────────────────────────────────

def test_permissive_no_header_is_allowed_as_before(wire):
    for method, path in USE_ROUTES:
        r = wire.client.request(method, path)
        assert r.status_code not in (401, 403), (method, path, r.status_code)
    assert wire.client.get("/iris/health").json()["authMode"] == "permissive"


def test_permissive_a_token_that_is_sent_must_be_good(wire, identity):
    bad = ["Bearer not-a-token", "Bearer a.b.c", "Basic dXNlcjpwYXNz", "Bearer ",
           identity.plain(exp=identity.now - 10, iat=identity.now - 600),      # expired
           identity.plain(kid=ME, seed=2),                                     # signed by another key
           identity.plain(kid="f" * 40, seed=1)]                               # not on the key list
    for token in bad:
        for method, path in USE_ROUTES:
            r = wire.client.request(method, path, headers={"Authorization": token})
            assert r.status_code == 401, (token[:24], method, path, r.status_code)
            body = r.json()
            assert body["origin"] == "iris" and body["reason"] == "unauthorized" and body["error"]
            assert r.headers["www-authenticate"].startswith("Bearer")
    assert wire.seen == []                                # nothing refused was sent on
    r = wire.client.post("/see", headers={"Authorization": identity.plain()})
    assert r.status_code == 200 and len(wire.seen) == 1


def test_open_routes_never_check_a_token(wire, identity, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("x")))
    for enforced in (False, True):
        if enforced:
            _enforce(monkeypatch)
            from iris import door
            monkeypatch.setattr(door, "gate", st.Gate())
        for path in ("/iris/health", "/health", "/openapi.json"):
            for hdr in ({}, {"Authorization": "Bearer junk"}):
                assert wire.client.get(path, headers=hdr).status_code == 200, (enforced, path, hdr)
        assert wire.client.get("/iris/whoami").status_code == 200


# ── enforced ─────────────────────────────────────────────────────────────────────

def test_enforced_every_other_route_needs_a_valid_token(wire, identity, monkeypatch):
    _enforce(monkeypatch)
    assert wire.client.get("/iris/health").json()["authMode"] == "enforced"
    for method, path in USE_ROUTES:
        r = wire.client.request(method, path)
        assert r.status_code == 401, (method, path, r.status_code)
        assert r.json()["reason"] == "unauthorized" and "enforced" in r.json()["error"]
        r = wire.client.request(method, path, headers={"Authorization": "Bearer junk"})
        assert r.status_code == 401, (method, path)
    assert wire.seen == []
    for token in (identity.plain(), identity.plain(kid=ADMIN, seed=3),      # an identity; the owner
                  identity.service("iris:use"), identity.service("arke:use iris:use")):
        for method, path in USE_ROUTES:
            r = wire.client.request(method, path, headers={"Authorization": token})
            assert r.status_code not in (401, 403), (method, path, r.status_code)


def test_enforced_a_service_token_needs_the_scope(wire, identity, monkeypatch):
    _enforce(monkeypatch)
    for scope in ("arke:use", "pan:read syrinx:read", "iris:admin"):
        r = wire.client.post("/see", headers={"Authorization": identity.service(scope)})
        assert r.status_code == 403, scope
        body = r.json()
        assert body["reason"] == "forbidden" and body["scope_required"] == "iris:use"
        assert "insufficient_scope" in r.headers["www-authenticate"]
    assert wire.seen == []


def test_refused_requests_are_not_counted_as_work(wire, monkeypatch):
    from iris import telemetry
    monkeypatch.setattr(telemetry, "last2h", telemetry.Last2h())
    _enforce(monkeypatch)
    assert wire.client.post("/see").status_code == 401
    assert telemetry.last2h.snapshot()["processed"] == 0


def test_the_mode_is_read_again_without_a_restart(wire, identity, monkeypatch):
    from iris import door
    clock = [0.0]
    monkeypatch.setattr(door, "gate", st.Gate(ttl=2.0, clock=lambda: clock[0]))
    assert wire.client.post("/see").status_code == 200
    (identity.config_dir / "config.toml").write_text('auth_mode = "enforced"\n')
    clock[0] = 1.9
    assert wire.client.post("/see").status_code == 200                 # still the cached reading
    clock[0] = 2.1
    assert wire.client.post("/see").status_code == 401
    (identity.config_dir / "config.toml").write_text('auth_mode = "permissive"\n')
    clock[0] = 4.2
    assert wire.client.post("/see").status_code == 200


def test_a_malformed_setting_is_enforced_and_health_says_why(wire, identity):
    (identity.config_dir / "config.toml").write_text('auth_mode = "enforcd"\n')
    body = wire.client.get("/iris/health").json()
    assert body["authMode"] == "enforced" and "enforcd" in body["authModeError"]
    assert wire.client.post("/see").status_code == 401


# ── whoami ───────────────────────────────────────────────────────────────────────

def test_whoami(wire, identity, monkeypatch):
    for enforced in (False, True):
        if enforced:
            from iris import door
            _enforce(monkeypatch)
            monkeypatch.setattr(door, "gate", st.Gate())
        mode = "enforced" if enforced else "permissive"
        assert wire.client.get("/iris/whoami").json() == {
            "identity": "subtexture", "caller": None, "actor": None, "service": "iris", "authMode": mode}
        body = wire.client.get("/iris/whoami", headers={"Authorization": identity.plain()}).json()
        assert body["caller"] == f"{SOUL}{ME}" and body["actor"] is None
        assert body["identity"] == "subtexture" and body["service"] == "iris" and body["authMode"] == mode
        body = wire.client.get("/iris/whoami", headers={
            "Authorization": identity.service("arke:use", name="render-ui")}).json()
        assert body["caller"] == f"{SOUL}{ME}" and body["actor"] == "render-ui"   # no scope needed to ask
        assert body["scope"] == ["arke:use"]
        for token in ("Bearer junk", "Basic abc",
                      identity.plain(exp=identity.now - 10, iat=identity.now - 600)):
            r = wire.client.get("/iris/whoami", headers={"Authorization": token})
            assert r.status_code == 401 and r.json()["reason"] == "unauthorized"


# ── a file path from a caller ────────────────────────────────────────────────────

def test_enforced_refuses_image_path_and_takes_uploads(wire, identity, monkeypatch):
    img = {"image": ("a.png", b"\x89PNG", "image/png")}
    # permissive: unchanged, the field goes through to irisd
    assert wire.client.post("/see", data={"image_path": "/tmp/a.png"}).status_code == 200
    assert wire.client.post("/embed", files=img, data={"image_path": "/tmp/a.png"}).status_code == 200
    n = len(wire.seen)
    _enforce(monkeypatch)
    from iris import door, percept
    monkeypatch.setattr(door, "gate", st.Gate())
    monkeypatch.setattr(percept, "forward", lambda *a: None)      # no node: the gaze goes to irisd
    tok = {"Authorization": identity.plain()}
    for path in ("/see", "/aes", "/vl", "/see_embed", "/embed", "/segment", "/see_pose",
                 "/percept/segment", "/percept/embed", "/percept/pose"):
        for kw in ({"data": {"image_path": "/tmp/a.png"}},                    # urlencoded
                   {"files": img, "data": {"image_path": "/tmp/a.png"}}):     # multipart
            r = wire.client.post(path, headers=tok, **kw)
            assert r.status_code == 403, (path, list(kw))
            assert r.json()["field"] == "image_path" and "upload" in r.json()["error"]
    assert len(wire.seen) == n                            # none reached irisd
    for path in ("/see", "/percept/embed"):
        assert wire.client.post(path, headers=tok, files=img, data={"image_path": ""}).status_code == 200
        assert wire.client.post(path, headers=tok, files=img).status_code == 200
    assert wire.client.post("/embed", headers=tok, data={"text": "a red cube"}).status_code == 200
    assert len(wire.seen) == n + 5
    sent = wire.seen[-1]
    assert sent[1].endswith("/embed")


# ── what goes on to irisd and to Arke ────────────────────────────────────────────

def test_the_callers_token_stops_at_the_door_for_irisd_and_goes_on_to_arke(wire, identity, monkeypatch):
    from iris import config, door
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        "http://127.0.0.1:9/gen" if k == ("gen", "url") else real(*k, default=default)))
    tok = identity.plain()
    for enforced in (False, True):
        if enforced:
            _enforce(monkeypatch)
            monkeypatch.setattr(door, "gate", st.Gate())
        wire.seen.clear()
        assert wire.client.post("/see", headers={"Authorization": tok, "X-Other": "kept"},
                                files={"image": ("a.png", b"x")}).status_code == 200
        assert wire.client.post("/percept/embed", headers={"Authorization": tok},
                                data={"text": "x"}).status_code in (200, 503)
        assert wire.client.post("/gen/video/pick/prompt", headers={"Authorization": tok},
                                json={}).status_code == 200
        to_irisd = [s for s in wire.seen if ":7500/" in s[1]]
        to_arke = [s for s in wire.seen if ":9/gen" in s[1]]
        assert to_irisd and to_arke
        assert all("authorization" not in h for _, _, h in to_irisd)
        assert to_irisd[0][2]["x-other"] == "kept"
        assert all(h["authorization"] == tok for _, _, h in to_arke)


def test_calls_with_no_caller_present_the_service_token_only_when_enforced(monkeypatch):
    from iris import door, neoforge_proxy, service_token
    minted = []
    monkeypatch.setattr(service_token, "_mint", lambda: minted.append(1) or "svc.token.x")
    sent = []
    monkeypatch.setattr(door, "_arke_request", lambda path, **kw: sent.append(kw) or (200, b"{}", "application/json"))
    neoforge_proxy.forward("internal/ping", method="GET")
    assert sent[-1]["headers"] == {} and minted == []          # permissive: nothing minted
    monkeypatch.setenv("SUBTEXTURE_AUTH_MODE", "enforced")
    monkeypatch.setattr(door, "gate", st.Gate())
    neoforge_proxy.forward("internal/ping", method="GET")
    neoforge_proxy._request("sdapi/v1/txt2img", method="POST", body=b"{}",
                            headers={"Content-Type": "application/json"})
    assert sent[-2]["headers"] == {"Authorization": "Bearer svc.token.x"}
    assert sent[-1]["headers"] == {"Content-Type": "application/json",
                                   "Authorization": "Bearer svc.token.x"}
    assert minted == [1]                                       # minted once, then kept
    neoforge_proxy._request("x", headers={"authorization": "Bearer callers"})
    assert sent[-1]["headers"] == {"authorization": "Bearer callers"}      # never replaced
    monkeypatch.setattr(service_token, "_mint", lambda: None)  # no grant on this machine
    service_token.reset()
    neoforge_proxy.forward("internal/ping", method="GET")
    assert sent[-1]["headers"] == {}


def test_minting_accepts_one_clean_token_and_nothing_else(monkeypatch):
    import subprocess
    from iris import service_token

    class Out:
        def __init__(self, code, text):
            self.returncode, self.stdout = code, text.encode()
    monkeypatch.undo()
    cases = [(0, "a.b.c\n", "a.b.c"), (1, "a.b.c\n", None), (0, "", None), (0, "two words\n", None)]
    for code, text, expect in cases:
        monkeypatch.setattr(subprocess, "run", lambda *a, _o=Out(code, text), **k: _o)
        assert service_token._mint() == expect

    def missing(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", missing)
    assert service_token._mint() is None

