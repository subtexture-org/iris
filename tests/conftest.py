"""Isolation for every test: no machine config, no machine state, no live services.

Four rules, enforced here so no test has to remember them:

  * Config. IRIS_CONFIG points at an empty file, the working directory holds no
    iris.yml, and HOME plus every XDG/Subtexture directory variable point into one
    throwaway directory. The suite therefore reads the packaged default
    (src/iris/iris.default.yml) and nothing else, and anything a test writes under
    "~" lands in the throwaway directory.
  * State. Logs, pid files and the memory CSV resolve under that same directory.
  * Tailnet. `tailscale status` is never run: node discovery fails as it would on a
    machine with no tailnet, unless a test supplies its own canned document.
  * Network. A socket may connect only to loopback, and never to the ports the
    real services use (7406, 7407, 7500-7511, and 1215-1227 from
    before the port change). A test that tries fails, even when the code
    under test swallowed the connection error: the attempt is recorded and the
    test is failed at teardown.

The environment is set at import time, before any `iris` module is imported, because
several modules read config while they are being imported.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(tempfile.mkdtemp(prefix="iris-tests-"))
_EMPTY_CONFIG = _ROOT / "empty-iris.yml"
_EMPTY_CONFIG.write_text("{}\n")
_CWD = _ROOT / "cwd"
_CWD.mkdir()

_ENV = {
    "IRIS_CONFIG": str(_EMPTY_CONFIG),
    "HOME": str(_ROOT / "home"),
    "XDG_CONFIG_HOME": str(_ROOT / "home" / ".config"),
    "XDG_STATE_HOME": str(_ROOT / "home" / ".local" / "state"),
    "SUBTEXTURE_CONFIG_DIR": str(_ROOT / "home" / ".config" / "subtexture"),
    "SUBTEXTURE_STATE_DIR": str(_ROOT / "home" / ".local" / "state" / "subtexture"),
}
_UNSET = ("SUBTEXTURE_AUTH_MODE", "SUBTEXTURE_IDENTITY_DIR", "PHALA_API_KEY", "SALAD_API_KEY",
          "PERCEPT_API_AUTH", "VLM_API_AUTH")

(_ROOT / "home").mkdir()
os.environ.update(_ENV)
for _name in _UNSET:
    os.environ.pop(_name, None)
os.chdir(_CWD)

SERVICE_PORTS = {7406, 7407, *range(7500, 7512), *range(1215, 1228)}
_violations: list[str] = []
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _refuse(address) -> str | None:
    """Why this destination is off limits, or None when it is allowed."""
    if not isinstance(address, tuple) or len(address) < 2:
        return None                                   # a unix socket path: local by nature
    host, port = str(address[0]), int(address[1])
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        return f"{host}:{port} is not loopback"
    if port in SERVICE_PORTS:
        return f"{host}:{port} is a live service port"
    return None


def _guarded_connect(self, address):
    why = _refuse(address)
    if why:
        _violations.append(why)
        raise ConnectionRefusedError(f"tests may not open this socket: {why}")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    why = _refuse(address)
    if why:
        _violations.append(why)
        raise ConnectionRefusedError(f"tests may not open this socket: {why}")
    return _real_connect_ex(self, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """Re-assert the isolated environment for each test and drop the config cache on
    both sides, so one test's override never reaches the next."""
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    for name in _UNSET:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(_CWD)
    from iris import config, percept, vlm
    config.reload()

    def no_tailnet(_spec):
        raise RuntimeError("tests have no tailnet")
    monkeypatch.setattr(percept, "_status", no_tailnet)
    monkeypatch.setattr(percept, "_nodes", {})        # no test starts with another's nodes
    monkeypatch.setattr(vlm, "_status", no_tailnet)
    # The door keeps one pooled HTTP client for the life of the process. Each test
    # client runs its own event loop, so a pooled connection must not outlive a test.
    from iris import door, secrets
    monkeypatch.setattr(door, "_aclient", None)
    secrets._said.clear()                             # each test sees its own warnings
    # A fresh gate, so no test sees another's cached auth mode or key list; and no
    # test runs git-lex to mint a service token.
    from iris import service_token, subtexture_auth
    monkeypatch.setattr(door, "gate", subtexture_auth.Gate())
    service_token.reset()
    monkeypatch.setattr(service_token, "_mint", lambda: None)
    _violations.clear()
    yield
    config.reload()
    if _violations:
        seen = ", ".join(sorted(set(_violations)))
        _violations.clear()
        pytest.fail(f"the test opened a forbidden socket: {seen}")

