"""vlm — relay for Bonsai 2 27B chat completions, served at /percept/vlm on port 7406.

Bonsai 2 27B (PrismML's ternary Qwen3.8-27B) is the caption model served here.
Callers send standard OpenAI chat-completions JSON. Backends, in order:
  the local llama.cpp server (iris.vlm_local) and the Salad CUDA nodes on the
  tailnet tagged `tag:vlm` (deploy/salad-vlm-bonsai), each request going to
  whichever is least busy for its size (in flight ÷ slots; local wins a tie);
  Phala only when neither is running and fallback_to_phala is true.

Iris works like a standard model API server to its caller: nothing is
refused for being busy, the caller needs no timeout or concurrency tuned to Iris, and
Iris keeps no line of its own and writes nothing.
  - A Salad node gets at most its slots (max_in_flight, its -np) at a time, so nothing
    ever waits in a queue on a machine Salad can take away. Beyond that, requests go to
    the Mac's server, which queues them in its own memory; it lives beside Iris, and a
    crash there resets the connection at once. Iris waits on it up to
    vlm.local.timeout_s (0 = without limit), then tries the next backend.
  - Iris owns the timer: a Salad call is abandoned the moment its node drops off the
    tailnet (watched_post), and a node's 502/503/504 is retried on the next server, so a
    lost box costs one roster refresh and a re-run, never a hang.
  - 503 only when no caption server can answer at all.

The wire contract:
1. Passthrough purity: caller's bytes are sent as-is; node's bytes are returned as-is.
2. Nothing is added in either direction. No relay headers, no relay fields: a caller
   cannot tell from the response that a relay was in the path, so clients work
   with or without one. Which backend answered is visible on
   /percept/health and in this process's log, never in the answer.
3. A backend that is not running is skipped silently; a backend that answers is final,
   whatever its status code.

"""
from __future__ import annotations

import sys
import threading
import time

import httpx

from . import config
from .salad_heal import Healer
from . import percept
from . import phala
# The tailnet read, the /healthz probe and the user:pass parse are the same for every
# Salad node class; one copy lives in percept and this roster shares it.
from .percept import _auth, _probe, _status, watched_post

_guard = threading.Lock()
_refresh_lock = threading.Lock()     # held by the one thread re-reading the tailnet
_healer = Healer("vlm")          # reallocates a Salad node that stays bad
_nodes: dict[str, dict] = {}          # name → {"url", "online", "ready", "error"}
# Calls running on each Salad node. Kept OUT of _nodes on purpose: refresh() rebuilds
# _nodes over several seconds of probing and swaps it in whole, so a count stored there
# would lose every decrement made during the probe and pin the node at full capacity.
_inflight: dict[str, int] = {}
_nodes_at = 0.0
_rr = 0                               # round-robin cursor across candidates
_MAX_STALENESS_S = 180.0


_local = {"in_flight": 0, "up": None}   # the Mac's own llama.cpp server; up: last known, None = never tried


class VLMUnavailableError(RuntimeError):
    def __init__(self, message: str, reason: str = "backend_down"):
        super().__init__(message)
        self.reason = reason


def spec() -> dict | None:
    s = config.get("vlm", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


def local_spec() -> dict | None:
    s = config.get("vlm", "local", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


def _try_local(ls: dict, body: bytes) -> tuple[int, bytes, str, dict[str, str]] | None:
    """One attempt at the Mac's own server. None = not running, or it failed mid-call;
    the caller moves on to the next backend."""
    url = str(ls.get("url") or "http://127.0.0.1:7508").rstrip("/")
    with _guard:
        _local["in_flight"] += 1
    t0 = time.time()
    try:
        r = httpx.post(
            f"{url}/v1/chat/completions", content=body,
            headers={"Content-Type": "application/json"},
            timeout=httpx.Timeout(connect=1.0, read=_local_read_timeout(ls), write=60.0, pool=5.0),
        )
    except httpx.ConnectError:
        _set_local_up(False, "not running")
        return None
    except httpx.HTTPError as e:
        _set_local_up(False, f"forward: {type(e).__name__}")
        return None
    finally:
        with _guard:
            _local["in_flight"] = max(0, _local["in_flight"] - 1)
    _set_local_up(True, "")
    _log_answer("local", int((time.time() - t0) * 1000))
    return r.status_code, r.content, r.headers.get("content-type", "application/json"), {}


def _local_read_timeout(ls: dict) -> float | None:
    """vlm.local.timeout_s: how long to wait for the local server's answer, counted
    from the last byte sent, queue time included. 0 or unset = wait without limit.
    A crash resets the connection at once whatever this is; the limit is for a server
    that keeps the connection open and never answers."""
    try:
        t = float(ls.get("timeout_s") or 0)
    except (TypeError, ValueError):
        return None
    return t if t > 0 else None


def _log_answer(backend: str, latency_ms: int) -> None:
    """Provenance lives here, not on the wire."""
    print(f"  iris.vlm: {backend} answered in {latency_ms} ms", file=sys.stderr)


def _set_local_up(up: bool, why: str) -> None:
    with _guard:
        was, _local["up"] = _local["up"], up
    if was is not up:                                          # say it once per change
        print(f"  iris.vlm: local {'up' if up else 'down (' + why + ')'}", file=sys.stderr)


def refresh(force: bool = False) -> None:
    """Re-read the tailnet and re-probe the tag:vlm nodes when the roster is older than
    refresh_s (or force). One refresh at a time: other callers use the roster as it
    stands; only a forced refresh waits for its turn (same rule as percept.refresh)."""
    s = spec()
    if s is None:
        return
    if not force and not _stale(s):
        return
    if not _refresh_lock.acquire(blocking=force):
        return
    try:
        if force or _stale(s):
            _refresh(s)
    finally:
        _refresh_lock.release()


def _static_nodes(s: dict) -> dict[str, dict]:
    """Caption nodes at fixed addresses, from vlm.static_nodes ({name: url}): servers that
    are not Salad nodes and carry no tailnet tag, such as a GPU box on the local network.
    They take the same password and paths as a Salad node and are probed the same way;
    the Salad healer never sees them."""
    nodes = s.get("static_nodes") or {}
    if not isinstance(nodes, dict):
        return {}
    return {str(n): {"url": str(u).rstrip("/"), "online": True, "ready": False, "error": None}
            for n, u in nodes.items() if u}


def _stale(s: dict) -> bool:
    with _guard:
        age = time.time() - _nodes_at
    return age >= float(s.get("refresh_s", 15) or 15)


def _refresh(s: dict) -> None:
    global _nodes, _nodes_at
    tag = str(s.get("tag") or "tag:vlm")
    port = int(s.get("port", 8000) or 8000)
    try:
        found = percept.parse_peers(_status(s), tag=tag, port=port)
    except Exception as e:                                     # noqa: BLE001
        print(f"  iris.vlm: discovery failed ({type(e).__name__}: {str(e)[:120]})",
              file=sys.stderr)
        with _guard:
            if time.time() - _nodes_at > _MAX_STALENESS_S:
                _nodes = {}
        return
    discovered = dict(found)
    found.update(_static_nodes(s))
    for name, node in found.items():
        if node["online"]:
            node["ready"], node["error"] = _probe(node["url"])
    _healer.observe(s.get("salad"), discovered)
    with _guard:
        was = {n for n, p in _nodes.items() if p["ready"]}
        now = {n for n, p in found.items() if p["ready"]}
        _nodes, _nodes_at = found, time.time()
    for n in sorted(now - was):
        print(f"  iris.vlm: +{n} ready at {found[n]['url']}", file=sys.stderr)
    for n in sorted(was - now):
        print(f"  iris.vlm: -{n} ({found.get(n, {}).get('error') or 'gone'})", file=sys.stderr)


def snapshot() -> dict:
    with _guard:
        return {
            "enabled": spec() is not None,
            "ready": sorted(n for n, p in _nodes.items() if p["ready"]),
            "nodes": {n: {k: p.get(k) for k in ("url", "online", "ready", "error")}
                         | {"in_flight": _inflight.get(n, 0)}
                      for n, p in _nodes.items()},
            "age_s": round(time.time() - _nodes_at, 1) if _nodes_at else None,
            "local": {"enabled": local_spec() is not None, "up": _local["up"],
                      "in_flight": _local["in_flight"]},
        }


def _node_alive(name: str) -> bool:
    """Still online on the tailnet; a missed health check does not abandon a call in
    flight (same rule as percept._url_alive)."""
    refresh()
    with _guard:
        return bool(_nodes.get(name, {}).get("online"))


def _mark_down(name: str, why: str) -> None:
    with _guard:
        if name in _nodes:
            _nodes[name]["ready"] = False
            _nodes[name]["error"] = why


def _candidate_nodes(slots: int | None) -> list[tuple[int, str, str]]:
    """The ready Salad nodes with a free slot (every ready node when slots is None), as
    [(in_flight, name, url), ...], least busy first; ties keep a round-robin order so
    two callers do not pile onto one card."""
    global _rr
    refresh()
    with _guard:
        ready = [(_inflight.get(name, 0), name, p["url"]) for name, p in _nodes.items()
                 if p["ready"] and (slots is None or _inflight.get(name, 0) < slots)]
        if not ready:
            return []
        start = _rr % len(ready)
        _rr += 1
        ordered = ready[start:] + ready[:start]
    return sorted(ordered, key=lambda x: x[0])


def forward(body: bytes) -> tuple[int, bytes, str, dict[str, str]]:
    """Forward a chat-completions request to the least busy caption server, Mac or Salad;
    Phala only when neither is running.

    Returns:
        (status_code, content_bytes, content_type, response_headers)
    """
    ls, s = local_spec(), spec()
    # Every backend, ordered by how full it is for its size (in flight ÷ slots); the Mac wins a tie.
    order: list[tuple[float, int, str, str | None]] = []
    if ls is not None:                     # tried even when last seen down: a refused localhost connect costs nothing
        order.append((_local["in_flight"] / max(1, int(ls.get("max_in_flight", 4) or 4)), 0, "local", None))
    if s is not None:
        slots = max(1, int(s.get("max_in_flight", 2) or 2))
        order += [(inflight / slots, 1, name, url) for inflight, name, url in _candidate_nodes(slots)]
    order.sort(key=lambda x: (x[0], x[1]))

    for _, _, name, url in order:
        if url is None:
            answered = _try_local(ls, body)
        else:
            answered = _try_nodes([(name, url)], body, _auth(s, "vlm"), float(s.get("timeout_s", 300) or 300),
                                  slots=slots)
        if answered is not None:
            return answered

    # The Mac's server is not running and every Salad slot is taken: queue on the least
    # busy Salad node rather than refuse. Only reached when the Mac is down.
    if s is not None:
        for _, name, url in _candidate_nodes(None):
            answered = _try_nodes([(name, url)], body, _auth(s, "vlm"), float(s.get("timeout_s", 300) or 300))
            if answered is not None:
                return answered

    if (s is None or bool(s.get("fallback_to_phala", True))) and phala.spec() is not None:
        t0 = time.time()
        status, content, ctype = phala.forward(body)
        _log_answer("phala", int((time.time() - t0) * 1000))
        return status, content, ctype, {}

    raise VLMUnavailableError("no caption server is running (the Mac's llama-server and every "
                              "Salad tag:vlm node are down) and the Phala fallback is off")


def _reserve(name: str, slots: int | None) -> bool:
    """Take one slot on a node, or say it is full. The check and the increment happen
    under one lock, so concurrent callers can never put more than `slots` calls on a
    node. slots None = no limit (the queue-on-Salad step, used only when the local
    server is down)."""
    with _guard:
        n = _inflight.get(name, 0)
        if slots is not None and n >= slots:
            return False
        _inflight[name] = n + 1
        return True


def _try_nodes(candidates: list[tuple[str, str]], body: bytes, auth, timeout: float,
               slots: int | None = None) -> tuple[int, bytes, str, dict[str, str]] | None:
    """Each candidate in turn until one answers; None when none did. A candidate whose
    slots were taken by another caller since it was listed is skipped, not waited on."""
    for name, url in candidates:
        if not _reserve(name, slots):
            continue
        t0 = time.time()
        try:
            r = watched_post(
                f"{url}/v1/chat/completions", lambda: _node_alive(name),
                content=body,
                headers={"Content-Type": "application/json"},
                auth=auth,
                timeout=httpx.Timeout(connect=5.0, read=timeout, write=60.0, pool=10.0),
            )
            latency_ms = int((time.time() - t0) * 1000)
        except httpx.HTTPError as e:
            _mark_down(name, f"forward: {type(e).__name__}")
            print(f"  iris.vlm: {name} ({url}) error: {type(e).__name__}; trying next", file=sys.stderr)
            continue
        finally:
            with _guard:
                _inflight[name] = max(0, _inflight.get(name, 1) - 1)
        if r.status_code in (502, 503, 504):
            # the node's proxy is up but its llama-server is not: the request's fault it is not
            _mark_down(name, f"forward: HTTP {r.status_code}")
            print(f"  iris.vlm: {name} ({url}) HTTP {r.status_code}; trying next", file=sys.stderr)
            continue

        # Which node answered and how long it took goes to the log, never onto the
        # answer: the response a caller sees is the backend's, byte for byte.
        _log_answer(name, latency_ms)
        ctype = r.headers.get("content-type", "application/json")
        return r.status_code, r.content, ctype, {}

    return None
