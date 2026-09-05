"""percept — where a gaze goes when a tailnet perception node can answer it.

Three of Iris's gazes (segment, embed, see_pose) are small models that block irisd's
main thread for seconds each. A `percept` node (deploy/salad-percept) serves the same
three routes with the same bodies on a cheap CUDA card over the tailnet. This module
is the ONE place Iris decides whether to send a gaze there:

    percept.call("segment", image=png_bytes, data={"prompts": "woman,dog"})  → dict | None

None means "nobody could" — no node ready, or every ready node failed — and the caller
runs the gaze locally exactly as before. Degraded is not broken: a node coming or
going changes latency, never the answer. The door uses this for the three routes
(so an external caller never waits behind irisd's thread), and the Eye uses it for
the same three gazes inside /run and /see_embed (so the pipeline gets the same win).

Discovery mirrors arke.discovery: `tailscale status --json`, keep peers carrying the
configured tag, dedupe a recreated container's ghost by hostname (prefer online, then
newest handshake), and admit only nodes whose /healthz answers 200 — a percept node
says 503 until all three models are hot, so a cold node is never handed work.

Config (iris.yml):
    percept:
      enabled: true
      tag: "tag:percept"
      port: 8000
      bin: "/opt/homebrew/bin/tailscale"
      api_auth: "user:pass"          # == PERCEPT_API_AUTH on the Salad group
      timeout_s: 120                 # one gaze, one node
      refresh_s: 20                  # how stale the node list may be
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

_guard = threading.Lock()
_nodes: dict[str, dict] = {}          # name → {"url", "online", "ready", "error"}
_nodes_at = 0.0
_rr = 0                               # round-robin cursor across ready nodes
_MAX_STALENESS_S = 180.0


def spec() -> dict | None:
    s = config.get("percept", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


def parse_peers(status: dict, *, tag: str, port: int) -> dict[str, dict]:
    """The tagged peers in one `tailscale status --json` document → {name: node}.
    Pure; tested on a canned document. Same ghost rule as Arke: a recreated Salad
    container rejoins under the same hostname while the old offline entry lingers,
    so an online peer wins and, between online peers, the newest handshake."""
    found: dict[str, dict] = {}
    for peer in (status.get("Peer") or {}).values():
        tags = list(peer.get("Tags") or [])
        if tag not in tags:
            continue
        ips = [ip for ip in (peer.get("TailscaleIPs") or []) if ":" not in ip]
        if not ips:
            continue
        name = (str(peer.get("HostName") or "").strip()
                or str(peer.get("DNSName") or "").split(".")[0] or ips[0])
        prev = found.get(name)
        if prev is not None:
            if not peer.get("Online"):
                continue
            if prev["online"] and str(peer.get("LastHandshake") or "") <= prev.get("_hs", ""):
                continue
        found[name] = {"url": f"http://{ips[0]}:{port}", "online": bool(peer.get("Online")),
                       "ready": False, "error": None,
                       "_hs": str(peer.get("LastHandshake") or "")}
    for p in found.values():
        p.pop("_hs", None)
    return found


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
    """Re-read the tailnet and re-probe every tagged node, if the list is older than
    refresh_s (or force). Failures keep the last good list — a flaky `tailscale
    status` must not empty the pool mid-flight; staleness past 3 min does."""
    global _nodes, _nodes_at
    s = spec()
    if s is None:
        return
    with _guard:
        age = time.time() - _nodes_at
    if not force and age < float(s.get("refresh_s", 20) or 20):
        return
    try:
        found = parse_peers(_status(s), tag=str(s.get("tag") or "tag:percept"),
                            port=int(s.get("port", 8000) or 8000))
    except Exception as e:                                     # noqa: BLE001
        print(f"  iris.percept: discovery failed ({type(e).__name__}: {str(e)[:120]})",
              file=sys.stderr)
        with _guard:
            if time.time() - _nodes_at > _MAX_STALENESS_S:
                _nodes = {}
        return
    for name, node in found.items():
        if node["online"]:
            node["ready"], node["error"] = _probe(node["url"])
    with _guard:
        was = {n for n, p in _nodes.items() if p["ready"]}
        now = {n for n, p in found.items() if p["ready"]}
        _nodes, _nodes_at = found, time.time()
    for n in sorted(now - was):
        print(f"  iris.percept: +{n} ready at {found[n]['url']}", file=sys.stderr)
    for n in sorted(was - now):
        print(f"  iris.percept: -{n} ({found.get(n, {}).get('error') or 'gone'})", file=sys.stderr)


def ready_urls() -> list[str]:
    refresh()
    with _guard:
        return [p["url"] for p in _nodes.values() if p["ready"]]


def snapshot() -> dict:
    """For /health: what percept believes right now, without a refresh."""
    with _guard:
        return {"enabled": spec() is not None,
                "ready": sorted(n for n, p in _nodes.items() if p["ready"]),
                "nodes": {n: {k: p[k] for k in ("url", "online", "ready", "error")}
                          for n, p in _nodes.items()},
                "age_s": round(time.time() - _nodes_at, 1) if _nodes_at else None}


def _mark_down(url: str, why: str) -> None:
    with _guard:
        for p in _nodes.values():
            if p["url"] == url:
                p["ready"], p["error"] = False, why


_MODEL_FOR = {"segment": "sam3", "embed": "embed", "see_pose": "pose"}


def _least_loaded(urls: list[str], gaze: str, max_queue: int) -> list[str]:
    """The candidates whose queue for this gaze's model is under max_queue, least
    loaded first (ties keep round-robin order). A node whose /healthz does not answer
    in 2 s, or reports no queue (a v1.1 node), is treated as loaded to the limit:
    it may still be tried, but after every node that answered."""
    model = _MODEL_FOR.get(gaze, gaze)
    scored: list[tuple[int, int, str]] = []
    for i, url in enumerate(urls):
        try:
            r = httpx.get(url + "/healthz", timeout=2.0)
            if r.status_code != 200:
                continue
            body = r.json()
        except (httpx.HTTPError, ValueError):
            continue                                   # not answering: not a candidate now
        if "queue" not in body:
            depth = max_queue                          # a v1.1 node reports no queue: assume full
        else:
            depth = int((body.get("queue") or {}).get(model, 0))
        if depth < max_queue:
            scored.append((depth, i, url))
    scored.sort()
    return [u for _, _, u in scored]


def _auth(s: dict) -> tuple[str, str] | None:
    raw = str(s.get("api_auth") or "").strip()
    if not raw or ":" not in raw:
        return None
    u, p = raw.split(":", 1)
    return (u, p)


def call(gaze: str, *, image: bytes | None = None, filename: str = "image.png",
         data: dict | None = None) -> dict | None:
    """One gaze, on the first ready node that answers. Tries each ready node once,
    starting round-robin so two callers do not pile onto the same card. A node that
    cannot be reached, or says 5xx, is marked down until the next refresh. A 4xx is
    the request's fault, not the node's — it comes back as {"_percept_error": ...}
    so the caller can decide; today every caller treats that as None and goes local.
    Returns None when no node could — the caller runs the gaze on the Mac."""
    global _rr
    s = spec()
    if s is None:
        return None
    urls = ready_urls()
    if not urls:
        return None
    with _guard:
        start = _rr % len(urls)
        _rr += 1
    order = urls[start:] + urls[:start]
    # NEVER WAIT IN A NODE'S LINE (2026-09-05): a relayed gaze holds irisd's main
    # thread for as long as the node takes, and one saturated 3060 took 12–30 s per
    # gaze. Ask each candidate how deep its queue is for THIS model (one 2 s GET,
    # ~100 ms on the wire) and send only where it is under `max_queue`; if every node
    # is busier than that, answer None and the Mac does the gaze itself right now.
    max_queue = int(s.get("max_queue", 1) or 1)
    order = _least_loaded(order, gaze, max_queue)
    if not order:
        return None
    timeout = float(s.get("timeout_s", 120) or 120)
    auth = _auth(s)
    files = {"image": (filename, image, "application/octet-stream")} if image is not None else None
    for url in order:
        try:
            r = httpx.post(f"{url}/{gaze}", data=data or {}, files=files, auth=auth,
                           timeout=httpx.Timeout(connect=3.0, read=timeout, write=30.0, pool=5.0))
        except httpx.HTTPError as e:
            _mark_down(url, f"{gaze}: {type(e).__name__}")
            print(f"  iris.percept: {url} {gaze} → {type(e).__name__}; trying next",
                  file=sys.stderr)
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                _mark_down(url, f"{gaze}: non-JSON 200")
                continue
        if r.status_code >= 500:
            _mark_down(url, f"{gaze}: HTTP {r.status_code}")
            print(f"  iris.percept: {url} {gaze} → HTTP {r.status_code}; trying next",
                  file=sys.stderr)
            continue
        # 4xx: our request was wrong for every node; do not burn the rest of the pool
        print(f"  iris.percept: {url} {gaze} → HTTP {r.status_code} {r.text[:120]}",
              file=sys.stderr)
        return None
    return None
