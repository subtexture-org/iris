"""The token Iris presents when it calls another Subtexture service on its own behalf.

A request the door relays for a caller carries that caller's own Authorization header
on to Arke, so Arke sees who asked. Some calls have no caller's header to carry: the
render lane (its request to Arke is made on a worker thread by shared code) and the
door's own background reads. For those, when the machine is in enforced mode, Iris
presents a service token: a short-lived token minted by `git lex identity token
--service iris` under a grant the machine's owner has issued to the service "iris".

The token is kept in memory for ten minutes and never written anywhere or logged. No
grant, or no git-lex on the machine: there is no token, the call goes out without an
Authorization header, and the other service answers 401 in enforced mode. In
permissive mode nothing is minted at all.
"""
from __future__ import annotations

import subprocess
import threading
import time

SERVICE = "iris"
TTL_S = 600.0

_lock = threading.Lock()
_cached: tuple[float, str | None] | None = None


def _mint() -> str | None:
    try:
        out = subprocess.run(["git", "lex", "identity", "token", "--service", SERVICE],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    token = out.stdout.decode("utf-8", "replace").strip()
    return token if token and not any(c.isspace() for c in token) else None


def get(*, refresh: bool = False) -> str | None:
    """The current service token, minting one when there is none younger than TTL_S.
    None when none can be minted; that answer is kept for TTL_S too, so a machine
    without a grant does not run git-lex on every request."""
    global _cached
    with _lock:
        now = time.monotonic()
        if not refresh and _cached is not None and now - _cached[0] < TTL_S:
            return _cached[1]
        _cached = (now, _mint())
        return _cached[1]


def reset() -> None:
    global _cached
    with _lock:
        _cached = None


def headers(mode: str, existing: dict | None = None) -> dict:
    """`existing` plus an Authorization header carrying the service token, when the
    mode is enforced, `existing` has no Authorization of its own and a token can be
    minted. Otherwise `existing` unchanged."""
    out = dict(existing or {})
    if mode != "enforced" or any(k.lower() == "authorization" for k in out):
        return out
    token = get()
    if token:
        out["Authorization"] = f"Bearer {token}"
    return out
