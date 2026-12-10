"""The door's local sidecars, as one table.

A sidecar is a process on this machine that the door starts, stops, probes and relays
to. Each row says everything those four jobs need, so adding a sidecar is one row
here, not a copy of a spawner, a stop call and a probe entry.

irisd and Arke are not in the table: they have their own start rules (irisd tees its
own log; Arke is only managed when configured). The fixed remote servers (face, dino)
are probed but never started, so telemetry lists them itself.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from dataclasses import dataclass

from . import config, proc


@dataclass(frozen=True)
class Sidecar:
    name: str                 # key in /iris/health `sidecars`, and the config section (dotted)
    label: str                # what the logs call it
    module: str               # started as `python -m <module> <args>`
    log: str                  # log file name under the state directory
    drain_s: int              # how long `iris stop` lets in-flight work finish before SIGKILL
    args: tuple[str, ...] = ()
    port_key: str = "port"    # which key of the module's settings() holds this process's port
    probed: bool = True       # False = an internal helper with no row of its own in health

    def section(self) -> dict:
        s = config.get(*self.name.split("."), default=None)
        return s if isinstance(s, dict) else {}

    def enabled(self) -> bool:
        return bool(self.section().get("enabled"))

    def settings(self) -> dict:
        return importlib.import_module(self.module).settings()

    def port(self) -> int | None:
        """The port this process listens on, or None when the sidecar is disabled."""
        return int(self.settings()[self.port_key]) if self.enabled() else None

    def config_error(self) -> str | None:
        """Why it cannot start from this config (a required key unset), or None."""
        check = getattr(importlib.import_module(self.module), "config_error", None)
        return check() if check else None

    def stop_label(self) -> str:
        return f"{self.label} ({self.name})"


# Start order. `iris stop` walks it backwards, so a wrapper stops before the server
# it depends on. Drain times: a caption in flight takes 10-15 s; one video embed is
# about 6 s plus decode; a batch of 32 short texts is about 2 s.
SIDECARS: tuple[Sidecar, ...] = (
    Sidecar("vlm.local", "llama-server", "iris.vlm_local", "vlm_local.log", 30),
    Sidecar("vlm.jev", "Bonsai-JEV llama-server", "iris.vlm_jev", "vlm_jev.log", 30,
            args=("llama",), port_key="llama_port", probed=False),
    Sidecar("vlm.jev", "Bonsai-JEV wrapper", "iris.vlm_jev", "vlm_jev.log", 15),
    Sidecar("video_embed", "video embed server", "iris.video_embed", "video_embed.log", 30),
    Sidecar("apple_vision", "Apple Vision server", "iris.apple_vision", "apple_vision.log", 15),
    Sidecar("gliner", "GLiNER server", "iris.gliner", "gliner.log", 15),
)


def log_dir() -> str:
    return os.path.expanduser("~/.local/state/iris")


def log_path(sc: Sidecar) -> str:
    return os.path.join(log_dir(), sc.log)


def ensure(sc: Sidecar) -> None:
    """Start one sidecar detached if it is enabled and nothing listens on its port.
    Its output is appended to its log file. Nothing restarts it if it dies later: the
    relay finds the port silent and answers 503."""
    port = sc.port()
    if port is None:
        print(f"  iris.boot: {sc.name} disabled — no {sc.label} to raise", file=sys.stderr)
        return
    err = sc.config_error()
    if err:
        print(f"  iris.boot: {sc.label} NOT started: {err}", file=sys.stderr)
        return
    pid = proc.listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: {sc.label} already listening on :{port} (pid {pid})", file=sys.stderr)
        return
    log = log_path(sc)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [sys.executable, "-m", sc.module, *sc.args]
    with open(log, "ab") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print(f"  iris.boot: {sc.label} not listening on :{port} — spawned "
          f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def probe_specs() -> dict[str, dict]:
    """name → {enabled, url, path} for telemetry: one entry per probed sidecar."""
    return {sc.name: {"enabled": sc.enabled(), "url": sc.section().get("url"), "path": "/health"}
            for sc in SIDECARS if sc.probed}
