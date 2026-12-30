"""The sidecar table (iris/sidecars.py): one row drives start, stop and the health probe."""
import sys


def _enable(monkeypatch, *names):
    """Turn the named config sections on, with the paths a start needs."""
    from iris import config
    real = config.get
    extra = {"vlm.local": {"bin": "/opt/x/llama-server", "model_dir": "/models/b"},
             "vlm.jev": {"dir": "/models/jev"}}

    def fake(*keys, default=None):
        v = real(*keys, default=default)
        dotted = ".".join(keys)
        if dotted in names and isinstance(v, dict):
            return v | {"enabled": True} | extra.get(dotted, {})
        if dotted == "vlm.local" and "vlm.jev" in names and isinstance(v, dict):
            return v | extra["vlm.local"]             # JEV runs the caption server's binary
        return v
    monkeypatch.setattr(config, "get", fake)


def test_nothing_is_started_or_stopped_when_every_sidecar_is_disabled(monkeypatch, capsys):
    from iris import door, sidecars
    spawned = []
    monkeypatch.setattr(sidecars.subprocess, "Popen", lambda *a, **k: spawned.append(a))
    for sc in sidecars.SIDECARS:
        assert sc.port() is None
        sidecars.ensure(sc)
    assert spawned == []
    assert "vlm.local disabled — no llama-server to raise" in capsys.readouterr().err
    stopped = []
    monkeypatch.setattr(door, "_stop_port", lambda port, label, drain, **kw: stopped.append(label) or True)
    monkeypatch.setattr(door, "_irisd_cmd", lambda: None)
    assert door._stop() is True
    assert stopped == ["iris"]


def test_enabled_sidecars_start_in_table_order_and_stop_in_reverse(monkeypatch, tmp_path):
    from iris import door, proc, sidecars
    _enable(monkeypatch, "vlm.local", "vlm.jev", "video_embed", "apple_vision", "gliner")
    monkeypatch.setattr(proc, "listener_pid", lambda port: None)
    spawned = []
    monkeypatch.setattr(sidecars.subprocess, "Popen",
                        lambda cmd, **k: spawned.append(cmd) or type("P", (), {"pid": 4321})())
    for sc in sidecars.SIDECARS:
        sidecars.ensure(sc)
    assert spawned == [[sys.executable, "-m", "iris.vlm_local"],
                       [sys.executable, "-m", "iris.vlm_jev", "llama"],
                       [sys.executable, "-m", "iris.vlm_jev"],
                       [sys.executable, "-m", "iris.video_embed"],
                       [sys.executable, "-m", "iris.apple_vision"],
                       [sys.executable, "-m", "iris.gliner"]]
    from iris import paths
    assert paths.log_file("iris-vlm-jev").exists() and paths.log_file("iris-gliner").exists()
    assert paths.pid_file("iris-vlm-jev-llama").read_text().strip() == "4321"

    stopped = []
    monkeypatch.setattr(door, "_stop_port", lambda port, label, drain, **kw: stopped.append((port, label, drain)) or True)
    monkeypatch.setattr(door, "_irisd_cmd", lambda: None)
    assert door._stop() is True
    assert stopped == [(7406, "iris", 5),
                       (7505, "GLiNER server (gliner)", 15),
                       (7504, "Apple Vision server (apple_vision)", 15),
                       (7503, "video embed server (video_embed)", 30),
                       (7502, "Bonsai-JEV wrapper (vlm.jev)", 15),
                       (7501, "Bonsai-JEV llama-server (vlm.jev)", 30),
                       (7508, "llama-server (vlm.local)", 30)]


def test_a_listening_sidecar_is_left_alone_and_an_unset_path_is_reported(monkeypatch, tmp_path, capsys):
    from iris import config, proc, sidecars
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        real(*k, default=default) | {"enabled": True} if k in (("gliner",), ("vlm", "local")) else real(*k, default=default)))
    monkeypatch.setattr(proc, "listener_pid", lambda port: 4242)
    spawned = []
    monkeypatch.setattr(sidecars.subprocess, "Popen", lambda cmd, **k: spawned.append(cmd))
    for sc in sidecars.SIDECARS:
        sidecars.ensure(sc)
    err = capsys.readouterr().err
    assert spawned == []
    assert "GLiNER server already listening on :7505 (pid 4242)" in err
    assert "llama-server NOT started: vlm.local.bin is not set" in err


def test_health_probes_come_from_the_same_table(monkeypatch):
    from iris import telemetry
    specs = telemetry.sidecar_specs()
    assert list(specs) == ["irisd", "vlm.local", "vlm.jev", "video_embed", "apple_vision",
                           "gliner", "embed8b", "siglip2", "iqa", "rerank", "text_steer", "face", "dino"]
    assert specs["irisd"] == {"enabled": True, "url": "http://127.0.0.1:7500", "path": "/health"}
    assert specs["gliner"] == {"enabled": False, "url": "http://127.0.0.1:7505", "path": "/health"}
    assert specs["embed8b"] == {"enabled": False, "url": "http://127.0.0.1:7509", "path": "/health"}
    assert specs["siglip2"] == {"enabled": False, "url": "http://127.0.0.1:7510", "path": "/health"}
    assert specs["iqa"] == {"enabled": False, "url": "http://127.0.0.1:7511", "path": "/health"}
    assert specs["rerank"] == {"enabled": False, "url": "http://127.0.0.1:7512", "path": "/health"}
    assert specs["text_steer"] == {"enabled": False, "url": "http://127.0.0.1:7513", "path": "/health"}
    assert specs["face"] == {"enabled": False, "url": "http://127.0.0.1:7507", "path": "/healthz"}


def test_stop_port_waits_for_the_process_then_kills_it(monkeypatch):
    """SIGTERM, wait for the process (not the port), SIGKILL when the drain runs out."""
    import signal
    from iris import proc
    sent, state = [], {"alive": True, "listening": True}

    def kill(pid, sig):
        if sig == 0:
            if not state["alive"]:
                raise ProcessLookupError
            return
        sent.append(sig)
        if sig == signal.SIGTERM:
            state["listening"] = False                # the listener drops at once
        if sig == signal.SIGKILL:
            state["alive"] = False
    monkeypatch.setattr(proc.os, "kill", kill)
    monkeypatch.setattr(proc.time, "sleep", lambda s: None)
    monkeypatch.setattr(proc, "listener_pid", lambda port: 77 if state["listening"] else None)
    assert proc.stop_port(1, "thing", 3) is True
    assert sent == [signal.SIGTERM, signal.SIGKILL]   # the port was free, the process was not
    monkeypatch.setattr(proc, "listener_pid", lambda port: None)
    assert proc.stop_port(1, "thing", 3) is True      # nothing listening is a success


def test_a_sidecar_on_another_machine_is_neither_started_nor_stopped(monkeypatch, capsys):
    from iris import config, door, proc, sidecars
    real = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        real(*k, default=default) | {"enabled": True, "url": "http://cpu-box.local:7510"}
        if k == ("siglip2",) else real(*k, default=default)))
    monkeypatch.setattr(proc, "listener_pid", lambda port: None)
    spawned = []
    monkeypatch.setattr(sidecars.subprocess, "Popen", lambda cmd, **k: spawned.append(cmd))
    sc = next(s for s in sidecars.SIDECARS if s.name == "siglip2")
    assert sc.remote() and sc.port() == 7510
    sidecars.ensure(sc)
    assert spawned == []
    assert "runs at http://cpu-box.local:7510" in capsys.readouterr().err
    stopped = []
    monkeypatch.setattr(door, "_stop_port", lambda port, label, drain, **kw: stopped.append(label) or True)
    monkeypatch.setattr(door, "_irisd_cmd", lambda: None)
    door._stop()
    assert stopped == ["iris"]
    assert sidecars.probe_specs()["siglip2"]["url"] == "http://cpu-box.local:7510"
