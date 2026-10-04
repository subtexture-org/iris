"""vlm — relay for Qwen 3.8 27B chat completions, served at the door's /percept/vlm.

Callers send standard OpenAI chat-completions JSON. Backends, in order (decision
2026-09-17, goodlux):
  1. the Mac's own llama.cpp server (iris.vlm_local) when it is running — the primary
     captioner;
  2. Salad 5090 nodes on the tailnet tagged `tag:vlm` — extra capacity, in-flight gated;
  3. Phala — last, when neither of the others can take the request.

The wire contract:
1. Passthrough purity: caller's bytes are sent as-is; node's bytes are returned as-is.
2. Nothing is added in either direction. No relay headers, no relay fields: a caller
   cannot tell from the response that a relay was in the path, because Pan must work
   with or without one (goodlux, 2026-09-18). Which backend answered is visible on
   /percept/health and in this process's log, never in the answer.
3. A backend that is not running is skipped silently; a backend that answers is final,
   whatever its status code.

Bonsai 2 27B (the ternary Qwen3.8-27B, deploy/salad-vlm-bonsai) has its own route,
/percept/bonsai, so its captions can be compared with the Q6_K's (goodlux, 2026-10-04).
Its nodes share tag:vlm and are told apart by the machine name the image gives itself,
`salad-bonsai-<machine id>`: /percept/vlm never sends to them, /percept/bonsai sends only
to them, with no local or Phala leg.
"""
from __future__ import annotations

import sys
import threading
import time

import httpx

from . import config
from . import percept
from . import phala
# The tailnet read, the /healthz probe and the user:pass parse are the same for every
# Salad node class; one copy lives in percept and this roster shares it.
from .percept import _auth, _probe, _status

_guard = threading.Lock()
_nodes: dict[str, dict] = {}          # name → {"url", "online", "ready", "error", "in_flight"}
_nodes_at = 0.0
_rr = 0                               # round-robin cursor across candidates
_MAX_STALENESS_S = 180.0
BONSAI_PREFIX = "salad-bonsai-"       # the hostname deploy/salad-vlm-bonsai/entrypoint.sh gives its nodes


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
    """One attempt at the Mac's own server. None = not running, full, or it failed
    mid-call; the caller moves on to the next backend."""
    url = str(ls.get("url") or "http://127.0.0.1:1219").rstrip("/")
    cap = int(ls.get("max_in_flight", 1) or 1)
    with _guard:
        if _local["in_flight"] >= cap:
            return None
        _local["in_flight"] += 1
    t0 = time.time()
    try:
        r = httpx.post(
            f"{url}/v1/chat/completions", content=body,
            headers={"Content-Type": "application/json"},
            timeout=httpx.Timeout(connect=1.0, read=float(ls.get("timeout_s", 300) or 300),
                                  write=60.0, pool=5.0),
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


def _log_answer(backend: str, latency_ms: int) -> None:
    """Provenance lives here, not on the wire."""
    print(f"  iris.vlm: {backend} answered in {latency_ms} ms", file=sys.stderr)


def _set_local_up(up: bool, why: str) -> None:
    with _guard:
        was, _local["up"] = _local["up"], up
    if was is not up:                                          # say it once per change
        print(f"  iris.vlm: local {'up' if up else 'down (' + why + ')'}", file=sys.stderr)


def refresh(force: bool = False) -> None:
    global _nodes, _nodes_at
    s = spec()
    if s is None:
        return
    with _guard:
        age = time.time() - _nodes_at
    if not force and age < float(s.get("refresh_s", 15) or 15):
        return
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
    for name, node in found.items():
        with _guard:
            node["in_flight"] = _nodes.get(name, {}).get("in_flight", 0)   # every node, online or not
        if node["online"]:
            node["ready"], node["error"] = _probe(node["url"])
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
            "ready": sorted(n for n, p in _nodes.items() if p["ready"] and not _is_bonsai(n)),
            "bonsai": sorted(n for n, p in _nodes.items() if p["ready"] and _is_bonsai(n)),
            "nodes": {n: {k: p.get(k) for k in ("url", "online", "ready", "error", "in_flight")}
                      for n, p in _nodes.items()},
            "age_s": round(time.time() - _nodes_at, 1) if _nodes_at else None,
            "local": {"enabled": local_spec() is not None, "up": _local["up"],
                      "in_flight": _local["in_flight"]},
        }


def _mark_down(name: str, why: str) -> None:
    with _guard:
        if name in _nodes:
            _nodes[name]["ready"] = False
            _nodes[name]["error"] = why


def _is_bonsai(name: str) -> bool:
    return name.startswith(BONSAI_PREFIX)


def _candidate_nodes(max_in_flight: int) -> list[tuple[str, str]]:
    """The Q6_K caption nodes for /percept/vlm: [(name, url), ...], least in-flight first."""
    return _ready_under_cap(max_in_flight, bonsai=False)


def _bonsai_nodes(max_in_flight: int) -> list[tuple[str, str]]:
    """The Bonsai nodes for /percept/bonsai, same ordering."""
    return _ready_under_cap(max_in_flight, bonsai=True)


def _ready_under_cap(max_in_flight: int, *, bonsai: bool) -> list[tuple[str, str]]:
    global _rr
    refresh()
    with _guard:
        ready = [(name, p["url"], p.get("in_flight", 0)) for name, p in _nodes.items()
                 if p["ready"] and _is_bonsai(name) == bonsai]
        if not ready:
            return []
        start = _rr % len(ready)
        _rr += 1
        ordered = ready[start:] + ready[:start]
        under_cap = [(inflight, name, url) for name, url, inflight in ordered if inflight < max_in_flight]
        under_cap.sort(key=lambda x: x[0])
        return [(name, url) for _, name, url in under_cap]


def forward(body: bytes) -> tuple[int, bytes, str, dict[str, str]]:
    """Forward a chat-completions request: the Mac's own server, then Salad nodes, then Phala.

    Returns:
        (status_code, content_bytes, content_type, response_headers)
    """
    ls = local_spec()
    if ls is not None:
        answered = _try_local(ls, body)
        if answered is not None:
            return answered
    s = spec()
    if s is not None:
        max_in_flight = int(s.get("max_in_flight", 2) or 2)
        candidates = _candidate_nodes(max_in_flight)
        auth = _auth(s)
        timeout = float(s.get("timeout_s", 180) or 180)

        answered = _try_nodes(candidates, body, auth, timeout)
        if answered is not None:
            return answered

        # If candidates were full but nodes exist and are ready:
        with _guard:
            ready_count = sum(1 for n, p in _nodes.items() if p["ready"] and not _is_bonsai(n))
        if ready_count > 0 and not candidates and not s.get("fallback_to_phala", True):
            raise VLMUnavailableError(f"all {ready_count} vlm node(s) at max capacity", reason="busy")

    # Fallback to Phala if enabled
    fallback_allowed = (s is None) or bool(s.get("fallback_to_phala", True))
    if fallback_allowed and phala.spec() is not None:
        t0 = time.time()
        status, content, ctype = phala.forward(body)
        latency_ms = int((time.time() - t0) * 1000)
        _log_answer("phala", latency_ms)
        return status, content, ctype, {}

    snap = snapshot()
    reason = "busy" if snap.get("ready") else "backend_down"
    raise VLMUnavailableError("no vlm node ready and phala fallback unavailable", reason=reason)


def forward_bonsai(body: bytes) -> tuple[int, bytes, str, dict[str, str]]:
    """Forward a chat-completions request to a Bonsai node, and only to one: no local,
    no Q6_K node, no Phala, so every answer on /percept/bonsai is Bonsai's."""
    s = spec()
    if s is None:
        raise VLMUnavailableError("vlm discovery is disabled in iris.yml")
    candidates = _bonsai_nodes(int(s.get("max_in_flight", 2) or 2))
    answered = _try_nodes(candidates, body, _auth(s), float(s.get("timeout_s", 180) or 180))
    if answered is not None:
        return answered
    reason = "busy" if snapshot().get("bonsai") else "backend_down"
    raise VLMUnavailableError("no bonsai node ready", reason=reason)


def _try_nodes(candidates: list[tuple[str, str]], body: bytes, auth, timeout: float
               ) -> tuple[int, bytes, str, dict[str, str]] | None:
    """Each candidate in turn until one answers; None when none did."""
    for name, url in candidates:
        with _guard:
            if name in _nodes:
                _nodes[name]["in_flight"] = _nodes[name].get("in_flight", 0) + 1
        t0 = time.time()
        try:
            r = httpx.post(
                f"{url}/v1/chat/completions",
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
                if name in _nodes:
                    _nodes[name]["in_flight"] = max(0, _nodes[name].get("in_flight", 1) - 1)

        # Which node answered and how long it took goes to the log, never onto the
        # answer: the response a caller sees is the backend's, byte for byte.
        _log_answer(name, latency_ms)
        ctype = r.headers.get("content-type", "application/json")
        return r.status_code, r.content, ctype, {}

    return None
