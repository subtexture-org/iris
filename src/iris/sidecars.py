"""The door's local sidecars, as one table.

A sidecar is a process on this machine that the door starts, stops, probes and relays
to. Each row says everything those four jobs need, so adding a sidecar is one row
here, not a copy of a spawner, a stop call and a probe entry.

irisd and Arke are not in the table: they have their own start rules (irisd tees its
own log; Arke is only managed when configured). The fixed remote servers (face, dino)
are probed but never started, so telemetry lists them itself.

A sidecar whose url names another machine runs there (the same module, started on
that machine): the door probes it and relays to it, and never starts or stops it.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from urllib.parse import urlparse

from . import config, paths, proc


@dataclass(frozen=True)
class Sidecar:
    name: str                 # key in /iris/health `sidecars`, and the config section (dotted)
    label: str                # what the logs call it
    module: str               # started as `python -m <module> <args>`
    daemon: str               # names its pid file and its log: <state>/run/<daemon>.pid, <state>/logs/<daemon>.log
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

    def remote(self) -> bool:
        """Its url names another machine, so it is not this door's to start or stop."""
        host = urlparse(str(self.section().get("url") or "")).hostname
        return host not in (None, "127.0.0.1", "localhost", "::1", "0.0.0.0")

    def port(self) -> int | None:
        """The port this process listens on, or None when the sidecar is disabled."""
        return int(self.settings()[self.port_key]) if self.enabled() else None

    def config_error(self) -> str | None:
        """Why it cannot start from this config (a required key unset), or None."""
        check = getattr(importlib.import_module(self.module), "config_error", None)
        return check() if check else None

    def stop_label(self) -> str:
        return f"{self.label} ({self.name})"

    def markers(self) -> tuple[str, ...]:
        """What this process's command line contains, to confirm a pid from its pid
        file. The caption servers replace themselves with llama-server on start."""
        return (self.module, "llama-server")


# Start order. `iris stop` walks it backwards, so a wrapper stops before the server
# it depends on. Drain times: a caption in flight takes 10-15 s; one video embed is
# about 6 s plus decode; a batch of 32 short texts is about 2 s; one image through the
# 8B embedder is a few seconds, and through SigLIP 2 or the quality model under one.
SIDECARS: tuple[Sidecar, ...] = (
    Sidecar("vlm.local", "llama-server", "iris.vlm_local", "iris-vlm-local", 30),
    Sidecar("vlm.jev", "Bonsai-JEV llama-server", "iris.vlm_jev", "iris-vlm-jev-llama", 30,
            args=("llama",), port_key="llama_port", probed=False),
    Sidecar("vlm.jev", "Bonsai-JEV wrapper", "iris.vlm_jev", "iris-vlm-jev", 15),
    Sidecar("video_embed", "video embed server", "iris.video_embed", "iris-video-embed", 30),
    Sidecar("apple_vision", "Apple Vision server", "iris.apple_vision", "iris-apple-vision", 15),
    Sidecar("gliner", "GLiNER server", "iris.gliner", "iris-gliner", 15),
    Sidecar("embed8b", "8B embed server", "iris.embed8b", "iris-embed8b", 30),
    Sidecar("siglip2", "SigLIP 2 server", "iris.siglip2", "iris-siglip2", 15),
    Sidecar("iqa", "image-quality server", "iris.iqa", "iris-iqa", 15),
    Sidecar("rerank", "reranker", "iris.rerank", "iris-rerank", 15),
    Sidecar("text_steer", "text steering server", "iris.text_steer", "iris-text-steer", 30),
)


def log_path(sc: Sidecar) -> str:
    return str(paths.log_file(sc.daemon))


def log_cap_bytes() -> int:
    """The size at which a log is capped (server.log_max_mb, shared by every log)."""
    return int(float(config.get("server", "log_max_mb") or 50) * 1024 * 1024)


def cap_logs() -> None:
    """Cap every enabled sidecar's log. A sidecar's output is a file handed to it at
    start (two of them become llama-server, which cannot rotate its own log), so the
    door does it from outside, at start and then once a minute: over the cap, the log
    is copied to <log>.1 and truncated in place."""
    cap = log_cap_bytes()
    for sc in SIDECARS:
        if sc.enabled():
            proc.cap_log(log_path(sc), cap)


def ensure(sc: Sidecar) -> None:
    """Start one sidecar detached if it is enabled and nothing listens on its port.
    Its output is appended to its log file and its pid is written to its pid file. Nothing restarts it if it dies later: the
    relay finds the port silent and answers 503."""
    port = sc.port()
    if port is None:
        print(f"  iris.boot: {sc.name} disabled — no {sc.label} to raise", file=sys.stderr)
        return
    if sc.remote():
        print(f"  iris.boot: {sc.label} runs at {sc.section().get('url')} — "
              "relayed to, not started here", file=sys.stderr)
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
    proc.cap_log(log, log_cap_bytes())
    cmd = [sys.executable, "-m", sc.module, *sc.args]
    with open(log, "ab") as lf:
        child = subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
    proc.write_pid(sc.daemon, child.pid)
    print(f"  iris.boot: {sc.label} not listening on :{port} — spawned "
          f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def probe_specs() -> dict[str, dict]:
    """name → {enabled, url, path} for telemetry: one entry per probed sidecar."""
    return {sc.name: {"enabled": sc.enabled(), "url": sc.section().get("url"), "path": "/health"}
            for sc in SIDECARS if sc.probed}
