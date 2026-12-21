"""Lifecycle: where state files live, pid files, the stop rule, and the `iris` command."""
import json
import os
import signal
import socket
import sys
from pathlib import Path

import pytest


# ── paths ────────────────────────────────────────────────────────────────────────
def test_paths_follow_the_stack_layout_and_its_overrides(monkeypatch, tmp_path):
    from iris import paths
    for name in ("SUBTEXTURE_CONFIG_DIR", "SUBTEXTURE_STATE_DIR", "SUBTEXTURE_IDENTITY_DIR",
                 "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)
    home = Path(os.path.expanduser("~"))
    assert paths.config_dir() == home / ".config" / "subtexture"
    assert paths.state_dir() == home / ".local" / "state" / "subtexture"
    assert paths.pid_file("iris") == home / ".local/state/subtexture/run/iris.pid"
    assert paths.log_file("irisd") == home / ".local/state/subtexture/logs/irisd.log"
    assert paths.app_state_dir("iris") == home / ".local/state/subtexture/iris"
    assert paths.secret_file("k") == home / ".config/subtexture/secrets/k"
    assert paths.jwks_file() == home / ".config/subtexture/identity/jwks.json"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xc"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xs"))
    assert paths.config_dir() == tmp_path / "xc" / "subtexture"
    assert paths.state_dir() == tmp_path / "xs" / "subtexture"
    monkeypatch.setenv("SUBTEXTURE_CONFIG_DIR", str(tmp_path / "sc"))
    monkeypatch.setenv("SUBTEXTURE_STATE_DIR", str(tmp_path / "ss"))
    assert paths.global_config_file() == tmp_path / "sc" / "config.toml"
    assert paths.log_file("iris") == tmp_path / "ss" / "logs" / "iris.log"
    monkeypatch.setenv("SUBTEXTURE_STATE_DIR", "")            # empty counts as unset
    assert paths.state_dir() == tmp_path / "xs" / "subtexture"

    # identity: the override, else <config>/identity, else ~/.lex/identity if only that exists
    assert paths.identity_dir() == tmp_path / "sc" / "identity"
    (home / ".lex" / "identity").mkdir(parents=True)
    assert paths.identity_dir() == home / ".lex" / "identity"
    (tmp_path / "sc" / "identity").mkdir(parents=True)
    assert paths.identity_dir() == tmp_path / "sc" / "identity"
    monkeypatch.setenv("SUBTEXTURE_IDENTITY_DIR", str(tmp_path / "id"))
    assert paths.jwks_file() == tmp_path / "id" / "jwks.json"
    import shutil
    shutil.rmtree(home / ".lex")


def test_state_files_default_under_the_state_directory_and_a_set_value_wins(monkeypatch, tmp_path):
    from iris import config, door, memlog, paths, server
    assert door._door_log_path() == str(paths.log_file("iris"))
    assert server._log_path() == str(paths.log_file("irisd"))
    assert memlog._logfile() == paths.app_state_dir("iris") / "memlog.csv"
    assert config.get("server", "log_max_mb") == 50 and config.get("server", "log_keep") == 1
    over = tmp_path / "iris.yml"
    over.write_text("server: {log_file: /var/tmp/door.log}\nmemlog: {path: /var/tmp/mem.csv}\n")
    monkeypatch.setenv("IRIS_CONFIG", str(over))
    config.reload()
    assert door._door_log_path() == "/var/tmp/door.log"
    assert memlog._logfile() == Path("/var/tmp/mem.csv")
    assert server._log_path() == str(paths.log_file("irisd"))


# ── pid files and the stop rule ──────────────────────────────────────────────────
def test_pid_file_round_trip_and_guarded_removal():
    from iris import paths, proc
    proc.write_pid("iris-test", 4242)
    assert paths.pid_file("iris-test").read_text() == "4242\n"
    assert proc.read_pid("iris-test") == 4242
    proc.remove_pid("iris-test", only_if=1)                    # not ours: left alone
    assert proc.read_pid("iris-test") == 4242
    proc.remove_pid("iris-test", only_if=4242)
    assert proc.read_pid("iris-test") is None
    paths.pid_file("iris-test").write_text("not a pid")
    assert proc.read_pid("iris-test") is None
    proc.remove_pid("iris-test")


def test_a_pid_from_a_file_is_only_used_when_it_is_confirmed(monkeypatch):
    """A pid file can name a pid the system has since given to something else. It is
    signalled only if it listens on the daemon's port or runs the daemon's command."""
    from iris import proc
    monkeypatch.setattr(proc, "alive", lambda pid: pid in (100, 200, 300))
    monkeypatch.setattr(proc, "listener_pid", lambda port: 300)
    cmds = {100: "/usr/bin/vim notes.txt", 200: "python -m iris.gliner", 300: "python x"}
    monkeypatch.setattr(proc, "command_of", lambda pid: cmds[pid])
    proc.write_pid("iris-gliner", 100)                         # reused by an editor
    assert proc.find_daemon("iris-gliner", 7505, ("iris.gliner",)) == 300   # falls back to the listener
    proc.write_pid("iris-gliner", 200)                         # ours, though not listening yet
    assert proc.find_daemon("iris-gliner", 7505, ("iris.gliner",)) == 200
    proc.write_pid("iris-gliner", 999)                         # dead
    assert proc.find_daemon("iris-gliner", 7505, ("iris.gliner",)) == 300
    proc.remove_pid("iris-gliner")
    assert proc.find_daemon("iris-gliner", 7505, ("iris.gliner",)) == 300
    monkeypatch.setattr(proc, "listener_pid", lambda port: None)
    assert proc.find_daemon("iris-gliner", 7505, ("iris.gliner",)) is None


def test_stop_signals_the_confirmed_pid_and_removes_its_pid_file(monkeypatch):
    from iris import proc
    state = {"alive": True}
    sent = []

    def kill(pid, sig):
        if sig == 0:
            if not state["alive"]:
                raise ProcessLookupError
            return
        sent.append((pid, sig))
        state["alive"] = False
    monkeypatch.setattr(proc.os, "kill", kill)
    monkeypatch.setattr(proc.time, "sleep", lambda s: None)
    monkeypatch.setattr(proc, "listener_pid", lambda port: 555 if state["alive"] else None)
    monkeypatch.setattr(proc, "command_of", lambda pid: "")
    proc.write_pid("iris-test", 555)
    assert proc.stop_port(1, "thing", 3, daemon="iris-test") is True
    assert sent == [(555, signal.SIGTERM)]
    assert proc.read_pid("iris-test") is None


def test_cap_log_keeps_one_old_file_and_lets_the_writer_carry_on(tmp_path):
    from iris import proc
    log = tmp_path / "s.log"
    with open(log, "ab") as writer:                            # a sidecar's stdout
        writer.write(b"a" * 2000)
        writer.flush()
        assert proc.cap_log(str(log), 5000) is False           # under the cap: untouched
        assert proc.cap_log(str(log), 1000) is True
        assert (tmp_path / "s.log.1").stat().st_size == 2000
        assert log.stat().st_size == 0
        writer.write(b"after\n")                               # append lands at the new end
        writer.flush()
        assert log.read_bytes() == b"after\n"
        writer.write(b"b" * 3000)
        writer.flush()
        assert proc.cap_log(str(log), 1000) is True
        assert (tmp_path / "s.log.1").read_bytes().startswith(b"after\n")   # the older .1 is replaced
    assert proc.cap_log(str(tmp_path / "missing.log"), 10) is False


# ── the command ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("argv, expect", [
    (["daemon", "run"], ("serve",)),
    (["daemon", "start"], ("start",)),
    (["start"], ("start",)),
    (["daemon", "stop"], ("stop", False)),
    (["stop", "--door-only"], ("stop", True)),
    (["daemon", "restart", "--door-only"], ("stop", True, "start")),
    (["restart"], ("stop", False, "start")),
    (["daemon", "status"], ("status", False)),
    (["status", "--json"], ("status", True)),
    (["daemon", "status", "--json"], ("status", True)),
])
def test_cli_verbs_and_their_aliases(monkeypatch, argv, expect):
    from iris import door
    calls = []
    monkeypatch.setattr(door, "_serve", lambda: calls.append("serve"))
    monkeypatch.setattr(door, "_start", lambda: calls.append("start") or 0)
    monkeypatch.setattr(door, "_stop", lambda door_only=False: calls.extend(["stop", door_only]) or True)
    monkeypatch.setattr(door, "_status", lambda as_json=False: calls.extend(["status", as_json]))
    monkeypatch.setattr(sys, "argv", ["iris", *argv])
    try:
        door.main()
    except SystemExit as e:
        assert e.code == 0
    assert tuple(calls) == expect


@pytest.mark.parametrize("argv", [[], ["daemon"], ["bogus"], ["start", "extra"],
                                  ["start", "--door-only"], ["stop", "--json"]])
def test_cli_prints_usage_and_exits_2_on_anything_else(monkeypatch, argv, capsys):
    from iris import door
    monkeypatch.setattr(sys, "argv", ["iris", *argv])
    with pytest.raises(SystemExit) as e:
        door.main()
    assert e.value.code == 2
    assert "iris daemon start" in capsys.readouterr().err


def test_start_reports_a_door_that_exits_early_with_the_log_tail(monkeypatch, capsys):
    from iris import door, proc
    monkeypatch.setattr(proc, "listener_pid", lambda port: None)
    monkeypatch.setattr(door, "_iris_health", lambda timeout=2.0: None)

    class Child:
        pid = 99

        def poll(self):
            return 2
    import subprocess

    def popen(cmd, stdout=None, **kw):
        stdout.write(b"iris: config.toml: expected a table at [server]\n")
        stdout.flush()
        assert kw["env"]["IRIS_DETACHED"] == "1" and kw["start_new_session"] is True
        return Child()
    monkeypatch.setattr(subprocess, "Popen", popen)
    assert door._start() == 1
    err = capsys.readouterr().err
    assert "exited with code 2" in err and "expected a table at [server]" in err


def test_start_times_out_with_the_log_tail_and_is_a_no_op_when_already_up(monkeypatch, capsys):
    import subprocess
    from iris import config, door, proc
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        0.3 if k == ("server", "start_timeout_s") else real(*k, default=default)))
    monkeypatch.setattr(proc, "listener_pid", lambda port: None)
    monkeypatch.setattr(door, "_iris_health", lambda timeout=2.0: None)

    class Child:
        pid = 99

        def poll(self):
            return None
    monkeypatch.setattr(subprocess, "Popen",
                        lambda cmd, stdout=None, **kw: stdout.write(b"still loading\n") and Child())
    assert door._start() == 1
    err = capsys.readouterr().err
    assert "did not answer" in err and "still loading" in err

    monkeypatch.setattr(proc, "listener_pid", lambda port: 7)
    monkeypatch.setattr(door, "_iris_health", lambda timeout=2.0: {"ok": True})
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not start a second door"))
    assert door._start() == 0
    assert "already running" in capsys.readouterr().out


def test_notification_can_be_turned_off(monkeypatch):
    import subprocess
    from iris import config, door
    monkeypatch.setattr(door.sys, "platform", "darwin")
    sent = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: sent.append(cmd[0]))
    door._shout("down", "irisd", 7500)
    assert sent == ["osascript"]
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        False if k == ("server", "notify") else real(*k, default=default)))
    door._shout("down", "irisd", 7500)
    assert sent == ["osascript"]                               # the banner still prints; no notification


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_daemon_start_status_stop_end_to_end(monkeypatch, tmp_path, capsys):
    """A real detached door on a throwaway port, with irisd and Arke pointed at closed
    ports: start returns 0 once /iris/health answers, the pid file and log exist,
    status --json prints the health body, stop ends the process and removes the pid."""
    from iris import config, door, paths, proc
    port, dead = _free_port(), _free_port()
    cfg = tmp_path / "iris.yml"
    cfg.write_text(f"""
server: {{port: {port}, start_timeout_s: 60}}
mlx: {{managed: false, port: {dead}}}
render: {{url: "http://127.0.0.1:{dead}/forge-neo"}}
percept: {{enabled: false}}
""")
    monkeypatch.setenv("IRIS_CONFIG", str(cfg))
    src = str(Path(door.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", src)
    monkeypatch.setattr(door, "_door_cmd", lambda: [sys.executable, "-m", "iris.door", "daemon", "run"])
    config.reload()
    try:
        assert door._start() == 0
        pid = proc.read_pid("iris")
        assert pid and proc.alive(pid)
        log = paths.log_file("iris")
        assert "iris (door) start" in log.read_text()
        health = door._iris_health()
        assert health["service"] == "iris" and health["port"] == port
        with pytest.raises(SystemExit):
            door._status(as_json=True)
        assert json.loads(capsys.readouterr().out.split("\n", 1)[1])["service"] == "iris"
        assert door._start() == 0                              # already running: a no-op
        assert proc.read_pid("iris") == pid
    finally:
        assert door._stop() is True
    assert not proc.alive(pid)
    assert proc.read_pid("iris") is None
    assert door._iris_health() is None


def test_irisd_binds_loopback_whatever_server_host_is(monkeypatch, tmp_path):
    import sys
    import uvicorn
    from iris import config, server
    seen = {}
    real = config.get
    monkeypatch.setattr(config, "get",
                        lambda *k, **kw: "0.0.0.0" if k == ("server", "host") else real(*k, **kw))
    monkeypatch.setattr(server, "_listener_pid", lambda port: None)
    monkeypatch.setattr(server, "_log_path", lambda: str(tmp_path / "irisd.log"))
    monkeypatch.setattr(sys, "stdout", sys.stdout)       # _serve tees both; put them back after
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    server._serve()
    assert seen["host"] == "127.0.0.1"
