"""vlm — relay for Qwen 3.8 27B chat completions on Salad RTX 5090 nodes (deploy/salad-vlm).

Serves the door's /percept/vlm route. Pan sends standard OpenAI chat-completions
JSON payloads. When Salad 5090 nodes are online with `tag:vlm`, requests are dispatched
across ready nodes with in-flight concurrency gating.

The wire contract:
1. Passthrough purity: caller's bytes are sent as-is; node's bytes are returned as-is.
2. Provenance is stamped exclusively in HTTP response headers:
   X-Iris-Backend, X-Iris-Device, X-Iris-Precision, X-Iris-Latency-Ms
3. Fallback: if no 5090 node is ready, falls back to Phala (if enabled in config).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Optional

import httpx

from . import config
from . import percept
from . import phala

_guard = threading.Lock()
_nodes: dict[str, dict] = {}          # name → {"url", "online", "ready", "error", "in_flight"}
_nodes_at = 0.0
_rr = 0                               # round-robin cursor across candidates
_MAX_STALENESS_S = 180.0


class VLMUnavailableError(RuntimeError):
    def __init__(self, message: str, reason: str = "backend_down"):
        super().__init__(message)
        self.reason = reason


def spec() -> dict | None:
    s = config.get("vlm", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


def _status(s: dict) -> dict:
    cmd = [str(s.get("bin") or "tailscale"), "status", "--json"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} → rc {out.returncode}: {out.stderr.strip()[:160]}")
    return json.loads(out.stdout or "{}")


def _probe(url: str, timeout: float = 3.0) -> tuple[bool, str | None]:
    try:
        r = httpx.get(url + "/healthz", timeout=timeout)
        return r.status_code == 200, (None if r.status_code == 200 else f"healthz {r.status_code}")
    except httpx.HTTPError as e:
        return False, f"{type(e).__name__}"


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
            "ready": sorted(n for n, p in _nodes.items() if p["ready"]),
            "nodes": {n: {k: p.get(k) for k in ("url", "online", "ready", "error", "in_flight")}
                      for n, p in _nodes.items()},
            "age_s": round(time.time() - _nodes_at, 1) if _nodes_at else None,
        }


def _mark_down(name: str, why: str) -> None:
    with _guard:
        if name in _nodes:
            _nodes[name]["ready"] = False
            _nodes[name]["error"] = why


def _auth(s: dict) -> tuple[str, str] | None:
    raw = str(s.get("api_auth") or "").strip()
    if not raw or ":" not in raw:
        return None
    u, p = raw.split(":", 1)
    return (u, p)


def _candidate_nodes(max_in_flight: int) -> list[tuple[str, str]]:
    """Returns [(name, url), ...] ordered by least in-flight under max_in_flight."""
    global _rr
    refresh()
    with _guard:
        ready = [(name, p["url"], p.get("in_flight", 0)) for name, p in _nodes.items() if p["ready"]]
        if not ready:
            return []
        start = _rr % len(ready)
        _rr += 1
        ordered = ready[start:] + ready[:start]
        under_cap = [(inflight, name, url) for name, url, inflight in ordered if inflight < max_in_flight]
        under_cap.sort(key=lambda x: x[0])
        return [(name, url) for _, name, url in under_cap]


def forward(body: bytes) -> tuple[int, bytes, str, dict[str, str]]:
    """Forward chat-completions request to Salad 5090 nodes or fallback to Phala.

    Returns:
        (status_code, content_bytes, content_type, response_headers)
    """
    s = spec()
    if s is not None:
        max_in_flight = int(s.get("max_in_flight", 2) or 2)
        candidates = _candidate_nodes(max_in_flight)
        auth = _auth(s)
        timeout = float(s.get("timeout_s", 180) or 180)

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

            headers = {
                "X-Iris-Backend": name,
                "X-Iris-Device": "NVIDIA GeForce RTX 5090",
                "X-Iris-Precision": "FP8",
                "X-Iris-Latency-Ms": str(latency_ms),
            }
            ctype = r.headers.get("content-type", "application/json")
            return r.status_code, r.content, ctype, headers

        # If candidates were full but nodes exist and are ready:
        with _guard:
            ready_count = sum(1 for p in _nodes.values() if p["ready"])
        if ready_count > 0 and not candidates and not s.get("fallback_to_phala", True):
            raise VLMUnavailableError(f"all {ready_count} vlm node(s) at max capacity", reason="busy")

    # Fallback to Phala if enabled
    fallback_allowed = (s is None) or bool(s.get("fallback_to_phala", True))
    if fallback_allowed and phala.spec() is not None:
        t0 = time.time()
        status, content, ctype = phala.forward(body)
        latency_ms = int((time.time() - t0) * 1000)
        headers = {
            "X-Iris-Backend": "phala",
            "X-Iris-Device": "cloud-tee",
            "X-Iris-Precision": "FP8",
            "X-Iris-Latency-Ms": str(latency_ms),
        }
        return status, content, ctype, headers

    snap = snapshot()
    reason = "busy" if snap.get("ready") else "backend_down"
    raise VLMUnavailableError("no vlm node ready and phala fallback unavailable", reason=reason)
