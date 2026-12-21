"""The controls list and a change to one control, with who may make it."""
import json

import pytest

from iris import config, telemetry
from test_auth import ADMIN, _enforce, identity, wire  # noqa: F401  (fixtures)

KEY = "local_models_load_at_boot"
FIELDS = {"id", "capability", "group", "order", "label", "help", "kind", "value", "target",
          "options", "state", "detail", "retryAfterMs", "canChange", "cannotChangeReason",
          "costs", "confirm", "needsRestart", "source", "changedAt", "version"}


@pytest.fixture(autouse=True)
def _no_control_values():
    config._controls_file().unlink(missing_ok=True)
    yield
    config._controls_file().unlink(missing_ok=True)
    config.reload()


def _irisd_runs_with(monkeypatch, value):
    monkeypatch.setattr(telemetry, "sidecars", lambda: {"irisd": {"up": True, KEY: value}})


def _entry(c, **kw):
    doc = c.get("/iris/controls", **kw).json()
    assert doc["service"] == "iris"
    return next(e for e in doc["controls"] if e["id"] == KEY)


def test_the_list_has_every_field(wire, monkeypatch):
    _irisd_runs_with(monkeypatch, True)
    e = _entry(wire.client)
    assert set(e) == FIELDS
    assert e["kind"] == "toggle" and e["value"] is True and e["source"] == "default"
    assert e["state"] == "ready" and e["needsRestart"] is True and e["canChange"] is True
    assert e["target"] is None and e["costs"] is None and e["confirm"]


def test_a_change_waits_for_the_restart_and_a_reset_undoes_it(wire, monkeypatch):
    _irisd_runs_with(monkeypatch, True)
    before = _entry(wire.client)
    r = wire.client.post(f"/iris/controls/{KEY}", json={"value": False, "version": before["version"]})
    after = r.json()
    assert r.status_code == 202 and after["state"] == "changing"
    assert after["value"] is True and after["target"] is False       # irisd still holds them
    assert after["source"] == "control" and after["changedAt"] and "irisd restart" in after["detail"]
    assert wire.client.get("/iris/health").json()[KEY] is True       # health says what runs
    config.reload()
    assert config.get(KEY) is False                                  # a process starting now
    _irisd_runs_with(monkeypatch, False)
    assert _entry(wire.client)["state"] == "ready" and _entry(wire.client)["value"] is False
    back = wire.client.post(f"/iris/controls/{KEY}", json={"reset": True}).json()
    assert back["target"] is True and back["source"] == "default" and back["changedAt"] is None
    config.reload()
    assert config.get(KEY) is True


def test_before_irisd_answers_the_value_is_the_one_it_will_start_with(wire):
    assert _entry(wire.client)["value"] is True
    r = wire.client.post(f"/iris/controls/{KEY}", json={"value": False})
    assert r.status_code == 200 and r.json()["value"] is False and r.json()["target"] is None


def test_the_controls_file_sets_nothing_but_its_own_keys():
    config._controls_file().parent.mkdir(parents=True, exist_ok=True)
    config._controls_file().write_text(json.dumps(
        {KEY: {"value": False}, "server": {"value": {"port": 1}}, "tier": {"value": "x"}}))
    config.reload()
    assert config.get(KEY) is False and config.file_value(KEY) == (True, "default")
    assert config.get("server", "port") != 1 and config.get("tier") != "x"


def test_a_stale_version_is_refused_with_409(wire, monkeypatch):
    _irisd_runs_with(monkeypatch, True)
    old = _entry(wire.client)["version"]
    wire.client.post(f"/iris/controls/{KEY}", json={"value": False})
    r = wire.client.post(f"/iris/controls/{KEY}", json={"value": True, "version": old})
    assert r.status_code == 409 and r.json()["error"] == "stale_version" and r.json()["detail"]
    assert _entry(wire.client)["target"] is False


@pytest.mark.parametrize("path,body,status,error", [
    ("/iris/controls/nope", {"value": True}, 404, "unknown_control"),
    (f"/iris/controls/{KEY}", {"value": "yes"}, 422, "bad_value"),
    (f"/iris/controls/{KEY}", {}, 422, "bad_value"),
    (f"/iris/controls/{KEY}", [1], 422, "bad_body"),
])
def test_a_refused_change_says_why(wire, path, body, status, error):
    r = wire.client.post(path, content=json.dumps(body))
    assert r.status_code == status and r.json()["error"] == error and r.json()["detail"]
    assert not config.control_values()


def test_enforced_only_the_owner_or_a_service_the_owner_gave_admin_may_change(
        wire, identity, monkeypatch):
    _enforce(monkeypatch)

    def change(token=None):
        return wire.client.post(f"/iris/controls/{KEY}", json={"value": False},
                                headers={"Authorization": token} if token else {})

    def can(token):
        return _entry(wire.client, headers={"Authorization": token})

    assert change().status_code == 401
    assert change(identity.plain()).status_code == 403                       # not the owner
    user = identity.service("iris:use", kid=ADMIN, seed=3)
    assert change(user).status_code == 403                                   # no admin scope
    assert can(user)["canChange"] is False and "iris:admin" in can(user)["cannotChangeReason"]
    stranger = identity.service("iris:use iris:admin", name="other-ui")      # granted by a non-owner
    r = change(stranger)
    assert r.status_code == 403 and "machine owner" in r.json()["error"]
    assert not config.control_values()
    admin = identity.service("iris:use iris:admin", kid=ADMIN, seed=3, name="owner-ui")
    assert can(admin)["canChange"] is True
    assert change(admin).status_code == 200
    assert change(identity.plain(kid=ADMIN, seed=3)).status_code == 200      # the owner's own token


def test_enforced_reading_the_list_needs_only_a_read_scope(wire, identity, monkeypatch):
    _enforce(monkeypatch)

    def read(scope, name):
        return wire.client.get("/iris/controls",
                               headers={"Authorization": identity.service(scope, name=name)})

    assert wire.client.get("/iris/controls").status_code == 401
    r = read("pan:read", "a")
    assert r.status_code == 403 and r.json()["scope_required"] == "iris:read"
    for i, scope in enumerate(["iris:read", "iris:use", "iris:admin"]):
        r = read(scope, f"s{i}")
        assert r.status_code == 200 and r.json()["controls"][0]["canChange"] is False
    r = wire.client.post("/see", headers={"Authorization": identity.service("iris:read", name="z")})
    assert r.status_code == 403                                 # read opens nothing else


def test_the_command_line_lists_and_sets(wire, monkeypatch, capsys):
    from iris import door
    _irisd_runs_with(monkeypatch, True)

    def call(method, route, body, token):
        r = wire.client.request(method, route, json=body)
        return r.status_code, r.json()

    monkeypatch.setattr(door, "_call", call)
    assert door._controls(False, None) == 0
    out = capsys.readouterr().out
    assert KEY in out and " on " in out and "ready" in out
    assert door._set_control(KEY, "off", False, None) == 0
    assert "on -> off" in capsys.readouterr().out
    assert door._set_control(KEY, "sideways", False, None) == 1
    assert "not changed (422)" in capsys.readouterr().err
    assert door._set_control(KEY, None, True, None) == 0
    assert "ready" in capsys.readouterr().out


@pytest.mark.parametrize("argv,call", [
    (["controls"], ("_controls", (False, None))),
    (["controls", "--json", "--token", "t"], ("_controls", (True, "t"))),
    (["set", KEY, "off"], ("_set_control", (KEY, "off", False, None))),
    (["set", KEY, "--default", "--token", "t"], ("_set_control", (KEY, None, True, "t"))),
])
def test_the_command_line_arguments(monkeypatch, argv, call):
    from iris import door
    got = []
    monkeypatch.setattr(door, call[0], lambda *a: got.append(a) or 0)
    monkeypatch.setattr("sys.argv", ["iris", *argv])
    with pytest.raises(SystemExit) as stop:
        door.main()
    assert stop.value.code == 0 and got == [call[1]]


@pytest.mark.parametrize("argv", [["set"], ["set", KEY], ["set", KEY, "off", "--default"],
                                  ["controls", "extra"], ["set", KEY, "off", "--json"]])
def test_a_malformed_command_prints_usage(monkeypatch, argv, capsys):
    from iris import door
    monkeypatch.setattr("sys.argv", ["iris", *argv])
    with pytest.raises(SystemExit) as stop:
        door.main()
    assert stop.value.code == 2 and "iris set <id>" in capsys.readouterr().err


def test_with_no_token_given_the_command_asks_git_lex(monkeypatch):
    import subprocess

    from iris import door
    asked = []

    def run(cmd, **kw):
        asked.append(cmd[4:])
        owner = "--owner" in cmd
        return subprocess.CompletedProcess(cmd, 1 if owner else 0, "" if owner else "session-token\n", "")
    monkeypatch.setattr(subprocess, "run", run)
    assert door._own_token(change=False) == "session-token" and asked == [["--owner"], []]
    asked.clear()
    assert door._own_token(change=True) is None and asked == [["--owner"]]   # never the session's
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "owner-token\n", ""))
    assert door._own_token(change=True) == "owner-token"

    def missing(cmd, **kw):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", missing)
    assert door._own_token(change=False) is None


def test_a_token_that_is_given_is_the_one_sent(monkeypatch):
    import httpx

    from iris import door
    sent = []

    def request(method, url, **kw):
        sent.append(kw["headers"])
        return httpx.Response(200, json={})
    monkeypatch.setattr(httpx, "request", request)
    monkeypatch.setattr(door, "_own_token", lambda change: "from-git-lex")
    door._call("GET", "/iris/controls", None, "given")
    monkeypatch.setenv("SUBTEXTURE_TOKEN", "from-env")
    door._call("GET", "/iris/controls", None, None)
    monkeypatch.delenv("SUBTEXTURE_TOKEN")
    door._call("POST", "/iris/controls/x", {}, None)
    assert [h["Authorization"] for h in sent] == ["Bearer given", "Bearer from-env", "Bearer from-git-lex"]


# ── models.restart ───────────────────────────────────────────────────────────────

def _restart_entry(c):
    return next(e for e in c.get("/iris/controls").json()["controls"] if e["id"] == "models.restart")


@pytest.fixture
def rig(wire, monkeypatch):
    """The model process as a pid that listens and a roster it reports."""
    from iris import door, proc

    class Rig:
        pid = 100
        ready = {"sam3": True, "vl": True}
        spawned: list = []

    r = Rig()
    r.spawned = []

    class Child:
        pid = 555

    monkeypatch.setattr(telemetry, "sidecars", lambda: {"irisd": (
        {"up": True, KEY: True, "ready": r.ready} if r.pid else {"up": False})})
    monkeypatch.setattr(proc, "listener_pid", lambda port: r.pid)
    monkeypatch.setattr(proc, "write_pid", lambda name, pid: None)
    monkeypatch.setattr(door, "_irisd_cmd", lambda: ["/venv/bin/irisd", "start"])
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: r.spawned.append(cmd) or Child())
    monkeypatch.setattr(door, "_restart", None)
    r.client = wire.client
    return r


def test_the_restart_action_runs_irisd_restart_and_follows_it_until_models_are_back(rig):
    e = _restart_entry(rig.client)
    assert e["kind"] == "action" and e["actionLabel"] == "Restart" and e["state"] == "ready"
    assert e["value"] is None and e["confirm"] and "sam3, vl" in e["detail"]
    r = rig.client.post("/iris/controls/models.restart", json={})
    assert r.status_code == 202 and rig.spawned == [["/venv/bin/irisd", "restart"]]
    assert "call in hand" in r.json()["detail"] and r.json()["retryAfterMs"] == 5000
    assert rig.client.post("/iris/controls/models.restart", json={}).status_code == 409   # busy
    rig.pid = None
    assert "starting again" in _restart_entry(rig.client)["detail"]
    rig.pid, rig.ready = 200, {"sam3": False, "vl": True}
    e = _restart_entry(rig.client)
    assert e["state"] == "changing" and "sam3=..." in e["detail"]
    rig.ready = {"sam3": True, "vl": True}
    assert _restart_entry(rig.client)["state"] == "ready" and len(rig.spawned) == 1


def test_a_restart_that_never_comes_back_is_reported_failed(rig, monkeypatch):
    from iris import door
    rig.client.post("/iris/controls/models.restart", json={"value": True})
    rig.pid = None
    monkeypatch.setattr(door, "_RESTART_GIVE_UP_S", -1.0)
    e = _restart_entry(rig.client)
    assert e["state"] == "failed" and "not back" in e["detail"]
    rig.client.post("/iris/controls/models.restart", json={})                # may be asked again
    assert len(rig.spawned) == 2


def test_a_model_process_iris_does_not_manage_cannot_be_restarted_from_here(rig, monkeypatch):
    from iris import door
    monkeypatch.setattr(door, "_irisd_cmd", lambda: None)
    assert _restart_entry(rig.client)["state"] == "unavailable"
    r = rig.client.post("/iris/controls/models.restart", json={})
    assert r.status_code == 409 and r.json()["error"] == "unavailable" and rig.spawned == []


@pytest.mark.parametrize("body", [{"value": False}, {"reset": True}, {"value": "now"}])
def test_the_restart_action_takes_nothing_but_a_plain_go(rig, body):
    r = rig.client.post("/iris/controls/models.restart", json=body)
    assert r.status_code == 422 and rig.spawned == []


def test_a_stopped_model_process_shows_failed_and_restart_starts_it(rig):
    rig.pid = None
    e = _restart_entry(rig.client)
    assert e["state"] == "failed" and "restart starts it" in e["detail"]
    assert rig.client.post("/iris/controls/models.restart", json={}).status_code == 202


# ── capability.<name>.prefer ─────────────────────────────────────────────────────

def _prefer_entry(gaze, irisd=None, ready=()):
    from iris import controls, percept
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(percept, "snapshot", lambda: {"ready": list(ready)})
        view = {"up": True, "load_at_boot": True} if irisd is None else irisd
        return {e["id"]: e for e in controls.entries(True, None, view | {
            "managed": True, "ready": {}, "restart": None, "begin_restart": lambda: None,
        })}[f"capability.{gaze}.prefer"]


def test_each_capability_with_two_sides_has_a_preference_that_defaults_to_nodes():
    for gaze in ("segment", "embed", "pose"):
        e = _prefer_entry(gaze, ready=["node-a"])
        assert (e["kind"], e["value"], e["source"]) == ("select", "nodes", "default")
        assert [o["value"] for o in e["options"]] == ["nodes", "local"]
        assert e["capability"] == f"percept/{gaze}" and e["detail"] == f"a node is taking {gaze}"


def test_the_detail_says_which_side_is_taking_it_now():
    assert _prefer_entry("pose")["detail"] == "a node cannot take pose now, so this machine is"
    down = _prefer_entry("pose", irisd={"up": False, "load_at_boot": True})
    assert down["state"] == "failed" and "nothing can take pose" in down["detail"]


def test_choosing_local_takes_effect_at_once_and_reset_undoes_it():
    from iris import controls, percept
    view = lambda: {"up": True, "load_at_boot": True, "managed": True, "ready": {},   # noqa: E731
                    "restart": None, "begin_restart": lambda: None}
    e = controls.change("capability.embed.prefer", {"value": "local"}, view)
    assert (e["value"], e["source"]) == ("local", "control") and e["changedAt"]
    assert percept.prefer("embed")[0] == "local" and percept.prefer("pose")[0] == "nodes"
    e = controls.change("capability.embed.prefer", {"reset": True}, view)
    assert (e["value"], e["source"]) == ("nodes", "default")
    with pytest.raises(controls.Refused) as r:
        controls.change("capability.embed.prefer", {"value": "off"}, view)
    assert (r.value.status, r.value.error) == (422, "unknown_option")
